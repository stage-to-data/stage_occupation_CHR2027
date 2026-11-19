"""Read an explicit frozen image manifest and extraction specification."""
from pathlib import Path
import math

import pandas as pd
import json

from perf_analytics.config.corpus import validate_image_records
from perf_analytics.config.paths import CRDL_IMAGES_FOLDER, CRDL_POSE_DATASET, CRDL_CORPUS_FOLDER


def load_config(path):
    path = Path(path).resolve()
    contents = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        config = json.loads(contents)
    else:
        import yaml
        config = yaml.safe_load(contents)
    if config["schema_version"] != 3:
        raise ValueError("Expected schema 3")
    dataset_version = config["dataset_version"]
    if not isinstance(dataset_version, str) or not dataset_version or dataset_version in {".", ".."} or "/" in dataset_version or "\\" in dataset_version:
        raise ValueError("dataset_version must be a single directory name")
    if config["segmentation"]["prompts"] != ["person", "screen"]:
        raise ValueError("This workflow requires person and screen prompts")
    segmentation = config["segmentation"]
    if type(segmentation["resolution"]) is not int or segmentation["resolution"] < 1:
        raise ValueError("Invalid segmentation resolution")
    if not 0 <= segmentation["confidence_threshold"] <= 1:
        raise ValueError("Invalid segmentation confidence threshold")
    body = config["body"]
    if (body["detector_name"] is not None or body["segmentor_name"] is not None
            or body["inference_type"] != "body" or body["use_mask"] is not True):
        raise ValueError("Expected mask-guided body inference without a separate detector/segmentor")
    tolerance = config["labels"]["screen_tolerance_px"]
    if not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid screen containment tolerance")
    sample_path = Path(config["sample_path"])
    if sample_path.is_absolute() or ".." in sample_path.parts:
        raise ValueError("sample_path must be relative to CRDL_CORPUS_FOLDER")
    source = CRDL_CORPUS_FOLDER / sample_path
    return config, source, CRDL_POSE_DATASET / dataset_version


def load_sample(source, *, require_exists=False, show_progress=False, corpus_root=CRDL_IMAGES_FOLDER):
    records = pd.read_csv(source, dtype={"performance_id": "string", "img_name": "string"})
    if records.empty:
        raise ValueError("Pose sample is empty")
    # Preserve all labels and rows. No performance-only, class, or quality exclusions.
    return validate_image_records(records, require_exists=require_exists,
                                  show_progress=show_progress, corpus_root=corpus_root)
