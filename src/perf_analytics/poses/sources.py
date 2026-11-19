"""Analysis-facing MHR70 inputs from the supplied pose dataset.

Adapters retain outcomes and scores without scientific exclusions. Instance IDs
are local to a source version, and never identify people across photographs.
No inference/model modules are imported here.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from perf_analytics.config.corpus import IMAGE_ID_COLUMNS, validate_image_records
from .artifacts import image_result_path, load_image_result, validate_dataset

KEYS = list(IMAGE_ID_COLUMNS)
POSE_FIELDS = ["pred_keypoints_2d", "pred_keypoints_3d", "pred_cam_t", "global_rot"]
SOURCE_COLUMNS = KEYS + ["detection_id", "pose_status", "pose_error", "stage_status",
                          "label_source", "bbox", "legacy_score", "segmentation_score"] + POSE_FIELDS
CONVENTIONS = {
    "skeleton": "mhr70", "bbox": "xyxy_original_pixels",
    "keypoints_2d": "original_image_xy_pixels",
    "keypoints_3d": "SAM3DBody_local_model_units",
    "camera_translation": "local_3d_plus_pred_cam_t_gives_camera_coordinates",
    "global_rotation": "ZYX_Euler_radians",
}


@dataclass
class PoseSource:
    images: pd.DataFrame
    poses: pd.DataFrame
    metadata: dict

    def validate(self):
        validate_image_records(self.images)
        missing = set(SOURCE_COLUMNS) - set(self.poses.columns)
        if missing:
            raise ValueError(f"Missing pose source columns: {sorted(missing)}")
        identity = KEYS + ["detection_id"]
        if self.poses[identity].isna().any().any() or self.poses.duplicated(identity).any():
            raise ValueError("Missing or duplicate pose instance identity")
        joined = self.poses.merge(self.images[KEYS], on=KEYS, how="left",
                                  validate="many_to_one", indicator=True)
        if not joined._merge.eq("both").all():
            raise ValueError("Pose references an unknown image")
        if not self.metadata.get("source_version") or self.metadata.get("conventions") != CONVENTIONS:
            raise ValueError("Missing source version or unsupported coordinate conventions")
        if not self.poses.pose_status.isin(["ok", "error"]).all():
            raise ValueError("Unsupported pose outcome")
        for row in self.poses.loc[self.poses.pose_status.eq("ok")].itertuples():
            for name, shape in zip(POSE_FIELDS, [(70, 2), (70, 3), (3,), (3,)]):
                if np.asarray(getattr(row, name), dtype=float).shape != shape:
                    raise ValueError(f"Invalid MHR70 pose array: {name}; expected {shape}")
        return self


def from_pose_dataset(dataset):
    """Adapt an assembled schema-3 PoseDataset, preserving all image outcomes."""
    validate_dataset(dataset)
    if dataset.metadata["stage"] != "poses":
        raise ValueError("Expected pose-stage data")
    poses = dataset.poses.merge(
        dataset.detections[KEYS + ["detection_id", "bbox", "segmentation_score"]],
        on=KEYS + ["detection_id"], how="left", validate="one_to_one")
    poses["legacy_score"] = np.nan
    return PoseSource(dataset.images.copy(), poses[SOURCE_COLUMNS].copy(), {
        "source_kind": "pose_dataset", "source_version": dataset.metadata["dataset_version"],
        "conventions": CONVENTIONS.copy(), "provenance": dataset.metadata.copy(),
    }).validate()


class PoseDatasetSourceReader:
    """Reuse an immutable dataset index across a batch; read pose files afresh.

    Processing may add per-image pose files while the metadata/image manifest
    remain fixed. A reader does not cache pose arrays or missing-file outcomes.
    """
    def __init__(self, stage_directory):
        from perf_analytics import provenance as artifact_files
        self.stage_directory = stage_directory = artifact_files.resolve(stage_directory)
        metadata = json.loads(artifact_files.resolve(stage_directory.parent / "metadata.json").read_text())
        manifest = validate_image_records(pd.read_parquet(artifact_files.resolve(stage_directory.parent / "images.parquet")))
        known = {tuple(row) for row in manifest[KEYS].itertuples(index=False, name=None)}
        self.metadata, self.known = metadata, known

    def load(self, *, records):
        records = validate_image_records(records)
        stage_directory = self.stage_directory
        metadata, known = self.metadata, self.known
        images, poses, image_provenance = [], [], []
        for _, record in records.iterrows():
            identity = tuple(record[key] for key in KEYS)
            path = image_result_path(stage_directory, *identity)
            if identity not in known or not path.exists():
                images.append({**record.to_dict(), "pose_status":
                               "outside_dataset" if identity not in known else "unprocessed"})
                continue
            part = load_image_result(path)
            if tuple(part.images.iloc[0][KEYS]) != identity:
                raise ValueError("Pose file identity differs from requested image")
            for key in ("schema_version", "dataset_version", "config", "source_sha256"):
                if part.metadata.get(key) != metadata.get(key):
                    raise ValueError(f"Incompatible pose file metadata: {key}")
            adapted = from_pose_dataset(part)
            images.append({**record.to_dict(), **adapted.images.iloc[0].to_dict()})
            poses.append(adapted.poses)
            image_provenance.append({**dict(zip(KEYS, identity)), "metadata": part.metadata.copy()})
        frame = pd.concat(poses, ignore_index=True) if poses else pd.DataFrame(columns=SOURCE_COLUMNS)
        return PoseSource(pd.DataFrame(images, columns=None if images else list(records.columns) + ["pose_status"]),
                          frame, {"source_kind": "pose_dataset", "source_version": metadata["dataset_version"],
                                  "conventions": CONVENTIONS.copy(), "provenance": metadata,
                                  "image_provenance": image_provenance}).validate()


def load_pose_dataset_source(stage_directory, *, records):
    """Load requested images, including explicit unprocessed/outside outcomes."""
    return PoseDatasetSourceReader(stage_directory).load(records=records)
