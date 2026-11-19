"""Small adapters for optional SAM3 / SAM 3D Body / MoGe2 inference.

Importing this module does not import models, initialize CUDA or download weights.
Only the explicit model builders may access upstream checkpoint services.
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def ensure_backend(name):
    root = Path(__file__).resolve().parents[2] / "external" / name
    if not root.is_dir():
        raise FileNotFoundError(f"Optional backend missing: {root}; see docs/inference.md")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def encode_rle(masks):
    """COCO RLE of masks, preserving the source >0 binarization and UTF-8 counts."""
    import torch
    from pycocotools import mask as mask_utils

    rles = []
    for mask in masks:
        values = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
        values = (np.squeeze(values) > 0).astype(np.uint8)
        rle = mask_utils.encode(np.asfortranarray(values))
        if isinstance(rle, list):
            rle = rle[0]
        rle["counts"] = rle["counts"].decode("utf-8")
        rles.append(rle)
    return rles


def decode_rle(rle):
    from pycocotools import mask as mask_utils

    value = dict(rle)
    if isinstance(value["counts"], str):
        value["counts"] = value["counts"].encode("utf-8")
    return np.squeeze(mask_utils.decode(value)).astype(np.uint8)


def sam3_process_one_image(img_path, processor, text_prompts):
    """Preserve prompt order, xyxy boxes, mask order and detector scores."""
    with Image.open(img_path) as image:
        inference_state = processor.set_image(image)
    detection_results = []
    for prompt in text_prompts:
        inference_state = processor.set_text_prompt(state=inference_state, prompt=prompt)
        masks, boxes, scores = (inference_state[key] for key in ("masks", "boxes", "scores"))
        if len(scores) == 0:
            continue
        detection_results.append({"image_path": img_path, "prompt": prompt,
                                  "boxes": boxes.detach().cpu().tolist(),
                                  "scores": scores.detach().cpu().tolist(),
                                  "masks": encode_rle(masks)})
        processor.reset_all_prompts(inference_state)
    return detection_results


def assign_stage_status(boxes, prompts, *, tolerance_px=5.0):
    """Inclusive screen containment in float32 xyxy pixels, in person order.

    A person inside any screen expanded by tolerance_px is off_stage. This is a
    geometric heuristic, not a human annotation of actor or audience identity.
    Float32 conversion preserves the development implementation's Torch rounding.
    """
    person_ids = [i for i, prompt in enumerate(prompts) if prompt == "person"]
    screen_ids = [i for i, prompt in enumerate(prompts) if prompt == "screen"]
    if not person_ids or not screen_ids:
        return ["on_stage"] * len(person_ids)
    people = np.asarray([boxes[i] for i in person_ids], dtype=np.float32)
    screens = np.asarray([boxes[i] for i in screen_ids], dtype=np.float32)
    if tolerance_px != 0.0:
        screens[:, :2] -= tolerance_px
        screens[:, 2:] += tolerance_px
    inside = ((people[:, None, :2] >= screens[None, :, :2]).all(axis=2)
              & (people[:, None, 2:] <= screens[None, :, 2:]).all(axis=2))
    return ["off_stage" if contained else "on_stage" for contained in inside.any(axis=1)]


def setup_sam_3d_body(*, hf_repo_id, detector_name, segmentor_name, fov_name, device):
    """Mask-guided body-only estimator using supplied boxes and MoGe2 intrinsics.

    Separate person detectors, segmentors, renderers and mesh visualization are
    unnecessary for this pipeline and are not imported here.
    """
    if detector_name is not None or segmentor_name is not None:
        raise ValueError("Expected supplied boxes/masks without another detector or segmentor")
    ensure_backend("sam-3d-body")
    from sam_3d_body import load_sam_3d_body_hf, SAM3DBodyEstimator

    model, model_cfg = load_sam_3d_body_hf(hf_repo_id, device=device)
    fov_estimator = None
    if fov_name:
        from tools.build_fov_estimator import FOVEstimator
        fov_estimator = FOVEstimator(name=fov_name, device=device)
    return SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg,
                             human_detector=None, human_segmentor=None,
                             fov_estimator=fov_estimator)
