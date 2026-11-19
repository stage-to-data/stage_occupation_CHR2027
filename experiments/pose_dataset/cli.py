"""CLI shared by the two extraction scripts; dry runs do not import GPU models."""
import argparse
import json
from pathlib import Path

from experiments.pose_dataset.config import load_config, load_sample
from experiments.pose_dataset.workflow import provenance
from experiments.pose_dataset.execution import (check_compatible, initialize_version, run_masks, run_poses, version_lock, validate_mask_inputs)
from perf_analytics.config.paths import CRDL_IMAGES_FOLDER
from perf_analytics.poses.artifacts import save_manifest


def main(stage):
    parser = argparse.ArgumentParser(description=f"Optional photograph processing: {stage}")
    parser.add_argument("--config", type=Path, required=True, help="Explicit JSON/YAML extraction specification and frozen manifest")
    parser.add_argument("--dry-run", action="store_true", help="Validate full sample and paths, without loading models or writing")
    parser.add_argument("--resume", action="store_true", help="Reuse successful image files and retry failures")
    args = parser.parse_args()
    config, source, root = load_config(args.config)
    print(f"Loading and validating image manifest: {source}", flush=True)
    sample = load_sample(source, require_exists=True, show_progress=True)
    output = root / stage
    print("Checking extraction provenance and dataset compatibility...", flush=True)
    metadata = provenance(config, source)
    specification = root / "metadata.json"
    if specification.exists():
        check_compatible(json.loads(specification.read_text()), metadata)
        if not args.resume and (stage == "masks" or any((root / "poses").rglob("*.parquet"))):
            raise FileExistsError("Dataset version exists; use --resume to retry failures")
    if stage == "poses" and args.dry_run:
        validate_mask_inputs(sample, metadata, root)
    print(json.dumps({"stage": stage, "source": str(source), "n_images": len(sample),
                      "output": str(output), "dry_run": args.dry_run}, indent=2))
    if args.dry_run:
        return
    with version_lock(root):
        # A completed masks stage is the expected input to the first poses call.
        initialize_version(root, metadata, resume=args.resume or stage == "poses")
        if stage == "poses" and any((root / "poses").rglob("*.parquet")) and not args.resume:
            raise FileExistsError("Poses exist; use --resume to retry failures")
        save_manifest(sample, metadata, root)
        result = _extract(stage, config, sample, metadata, root)
    print(json.dumps(result.as_dict(), indent=2))
    print(f"Results: {output}")


def _build_mask_detector(config):
    # Called on the first image requiring segmentation, never on a completed resume.
    from experiments.pose_dataset.models import ensure_backend, sam3_process_one_image
    ensure_backend("sam3")
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    processor = Sam3Processor(
        build_sam3_image_model(device=config["body"]["device"]),
        device=config["body"]["device"],
        resolution=config["segmentation"]["resolution"],
        confidence_threshold=config["segmentation"]["confidence_threshold"],
    )
    def detect(path):
        return sam3_process_one_image(path, processor, config["segmentation"]["prompts"])
    return detect


def _build_body_estimator(config):
    from experiments.pose_dataset.models import setup_sam_3d_body
    body = config["body"]
    return setup_sam_3d_body(**{key: body[key] for key in
                              ("hf_repo_id", "detector_name", "segmentor_name", "fov_name", "device")})


def _body_keypoint_indices():
    from perf_analytics.poses.mhr70 import MAIN_BODY_KPS
    return list(MAIN_BODY_KPS.values())


def _extract(stage, config, sample, metadata, root):
    if stage == "masks":
        detector = None
        def prepare():
            nonlocal detector
            detector = _build_mask_detector(config)
        def detect(path):
            return detector(path)
        return run_masks(sample, detect, metadata, root, prepare=prepare)

    estimator = None
    def prepare_body():
        nonlocal estimator
        indices = _body_keypoint_indices()
        estimator = _build_body_estimator(config)
        return indices
    def infer(path, boxes, masks):
        body = config["body"]
        return estimator.process_one_image(str(path), bboxes=boxes, masks=masks,
                                           use_mask=body["use_mask"], inference_type=body["inference_type"], cam_int=None)
    def decode(mask):
        from experiments.pose_dataset.models import decode_rle
        return decode_rle(mask)
    def labels(boxes, prompts):
        from experiments.pose_dataset.models import assign_stage_status
        return assign_stage_status(boxes, prompts, tolerance_px=config["labels"]["screen_tolerance_px"])
    return run_poses(sample, infer, decode, labels, prepare_body, metadata, root,
                     corpus_root=CRDL_IMAGES_FOLDER)
