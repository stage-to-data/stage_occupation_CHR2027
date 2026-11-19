"""Photograph-to-pose orchestration; model dependencies load only on demand."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from PIL import Image

from perf_analytics.config.corpus import IMAGE_ID_COLUMNS, image_path
from perf_analytics.config.paths import CRDL_IMAGES_FOLDER
from perf_analytics.poses.artifacts import DETECTION_COLUMNS, POSE_COLUMNS, PARAMETER_COLUMNS, PoseDataset, validate_dataset
from perf_analytics.poses.quality import bbox_area_fraction, compute_keypoints_out_of_frame_ratio

KEYS = list(IMAGE_ID_COLUMNS)


def backend_provenance(directory):
    """Reject enclosing-project Git revisions; fingerprint available backend code."""
    directory = Path(directory).resolve()
    revision = None
    if directory.is_dir():
        try:
            toplevel = subprocess.check_output(
                ["git", "-C", str(directory), "rev-parse", "--show-toplevel"],
                text=True, stderr=subprocess.DEVNULL).strip()
            if Path(toplevel).resolve() == directory:
                revision = subprocess.check_output(
                    ["git", "-C", str(directory), "rev-parse", "HEAD"],
                    text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    files = {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(directory.rglob("*.py")) if path.is_file()}
    return {"revision": revision, "python_source_sha256": files,
            "weights_fingerprinted": False}


def provenance(config, source):
    root = Path(__file__).resolve().parents[2]
    revisions, backends = {}, {}
    for name, directory in [("project", root), ("sam3", root / "external/sam3"),
                            ("sam-3d-body", root / "external/sam-3d-body")]:
        if name == "project":
            try:
                revisions[name] = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"],
                                                          text=True, stderr=subprocess.DEVNULL).strip()
            except (OSError, subprocess.CalledProcessError):
                revisions[name] = None
        else:
            backends[name] = backend_provenance(directory)
            revisions[name] = backends[name]["revision"]
    packages = {}
    for name in ("torch", "torchvision", "numpy", "pandas", "Pillow", "transformers", "huggingface-hub",
                 "sam3", "moge", "pycocotools", "roma", "opencv-python", "timm", "pytorch-lightning",
                 "omegaconf", "yacs", "einops", "PyYAML"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"schema_version": 3, "dataset_version": config["dataset_version"], "config": deepcopy(config),
            "created_utc": datetime.now(timezone.utc).isoformat(), "source": str(source),
            "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            "code_revisions": revisions, "packages": packages,
            "backend_provenance": backends,
            "workflow_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for folder in (root / "experiments/pose_dataset", root / "src/perf_analytics/poses")
                                for path in sorted(folder.glob("*.py"))},
            "conventions": {"bbox": "xyxy pixels in original inference image",
                            "pred_keypoints_2d": "MHR70 xy pixels in original inference image",
                            "pred_keypoints_3d": "SAM 3D Body local coordinates, unmodified model units",
                            "pred_cam_t": "model translation; camera keypoints = local + translation",
                            "global_rot": "SAM 3D Body ZYX Euler angles in radians",
                            "world_coordinates": "not computed", "exif_orientation": "no additional EXIF transpose",
                            "label_source": "screen_hard_containment; heuristic, not human annotation"}}


def extract_masks(records, detect, metadata, *, corpus_root=CRDL_IMAGES_FOLDER):
    """detect(path) returns existing sam3_process_one_image output; keep empty images."""
    images = records.copy().reset_index(drop=True)
    images["mask_status"] = "pending"
    images["mask_error"] = None
    images["img_width"] = np.nan
    images["img_height"] = np.nan
    rows = []
    for index, row in images.iterrows():
        identity = {key: row[key] for key in KEYS}
        try:
            path = image_path(**identity, corpus_root=corpus_root)
            with Image.open(path) as image:
                images.loc[index, ["img_width", "img_height"]] = image.size
            image_rows = []
            for output in detect(path):
                lengths = [len(output[key]) for key in ("boxes", "scores", "masks")]
                if len(set(lengths)) != 1:
                    raise ValueError("SAM boxes/scores/masks differ in length")
                for box, score, mask in zip(output["boxes"], output["scores"], output["masks"]):
                    image_rows.append({**identity, "detection_id": len(image_rows), "prompt": output["prompt"],
                                       "bbox": np.asarray(box), "segmentation_score": float(score), "mask_rle": mask})
            rows.extend(image_rows)
            images.loc[index, "mask_status"] = "ok"
        except Exception as error:
            images.loc[index, "mask_status"] = "error"
            images.loc[index, "mask_error"] = f"{type(error).__name__}: {error}"
    detections = pd.DataFrame(rows, columns=DETECTION_COLUMNS)
    counts = detections.groupby(KEYS).size().rename("n_detections").reset_index()
    people = detections.loc[detections.prompt.eq("person")].groupby(KEYS).size().rename("n_people").reset_index()
    images = images.merge(counts, on=KEYS, how="left", validate="one_to_one").merge(
        people, on=KEYS, how="left", validate="one_to_one")
    for column in ("n_detections", "n_people"):
        images[column] = images[column].fillna(0).astype("Int64")
        images.loc[images.mask_status.eq("error"), column] = pd.NA
    metadata = {**deepcopy(metadata), "stage": "masks"}
    result = PoseDataset(images, detections, pd.DataFrame(columns=POSE_COLUMNS), metadata)
    validate_dataset(result)
    return result


def extract_poses(dataset, infer, decode_mask, label_people, keypoint_indices, *, corpus_root=CRDL_IMAGES_FOLDER):
    """Attach outputs by checked positional correspondence to source person IDs.

    A count/order mismatch fails the whole image instead of silently mislabelling
    people. Failed people keep source detections and explicit error outcomes.
    """
    validate_dataset(dataset)
    if dataset.metadata["stage"] != "masks":
        raise ValueError("Expected a mask-stage snapshot")
    images = dataset.images.copy()
    images["pose_status"] = "not_attempted"
    images["pose_error"] = None
    rows = []
    groups = {key: group for key, group in dataset.detections.groupby(KEYS, sort=False)}
    for index, image in images.iterrows():
        identity = {key: image[key] for key in KEYS}
        detections = groups.get(tuple(identity.values()), dataset.detections.iloc[:0])
        people = detections.loc[detections.prompt.eq("person")]
        if image.mask_status != "ok":
            images.loc[index, "pose_status"] = "upstream_error"
            continue
        if people.empty:
            images.loc[index, "pose_status"] = "no_people"
            continue
        labels = label_people(detections.bbox.tolist(), detections.prompt.tolist())
        if len(labels) != len(people):
            raise ValueError("Stage-label count mismatch")
        outcomes = []
        try:
            boxes = np.stack(people.bbox)
            masks = np.stack([decode_mask(mask) for mask in people.mask_rle])
            outputs = infer(image_path(**identity, corpus_root=corpus_root), boxes, masks)
            if outputs is None or len(outputs) != len(people):
                raise ValueError("Pose/person count mismatch")
            for (_, person), output, label in zip(people.iterrows(), outputs, labels):
                if not np.allclose(output["bbox"], person.bbox, rtol=0, atol=1e-3):
                    raise ValueError("Pose/person bbox order mismatch")
                arrays = {name: np.asarray(output[name]) for name in
                          ("pred_keypoints_2d", "pred_keypoints_3d", "pred_cam_t", "global_rot")}
                expected = [(70, 2), (70, 3), (3,), (3,)]
                if any(value.shape != shape or not np.isfinite(value).all()
                       for value, shape in zip(arrays.values(), expected)):
                    raise ValueError("Invalid pose shape or non-finite output")
                outcomes.append({**identity, "detection_id": person.detection_id, "pose_status": "ok", "pose_error": None,
                                 "stage_status": label, "label_source": "screen_hard_containment", **arrays,
                                 "focal_length": float(output["focal_length"]) if output.get("focal_length") is not None else None,
                                 **{name: np.asarray(output[name]) if output.get(name) is not None else None
                                    for name in PARAMETER_COLUMNS},
                                 "bbox_area_fraction": bbox_area_fraction(person.bbox, image.img_width, image.img_height),
                                 "kp_out_of_frame_ratio": compute_keypoints_out_of_frame_ratio(
                                     arrays["pred_keypoints_2d"], image.img_width, image.img_height, keypoint_indices)})
            images.loc[index, "pose_status"] = "ok"
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            images.loc[index, ["pose_status", "pose_error"]] = ["error", message]
            outcomes = [{**identity, "detection_id": person.detection_id, "pose_status": "error", "pose_error": message,
                         "stage_status": label, "label_source": "screen_hard_containment"}
                        for (_, person), label in zip(people.iterrows(), labels)]
        rows.extend(outcomes)
    metadata = {**deepcopy(dataset.metadata), "stage": "poses",
                "pose_created_utc": datetime.now(timezone.utc).isoformat(),
                "quality_keypoint_indices": list(keypoint_indices)}
    result = PoseDataset(images, dataset.detections.copy(), pd.DataFrame(rows, columns=POSE_COLUMNS), metadata)
    validate_dataset(result)
    return result
