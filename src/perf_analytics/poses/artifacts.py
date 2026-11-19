"""Versioned pose artifacts, independent of GPU/model dependencies.

Detection IDs identify instances within one dataset version, never people across photographs.
Parquet schemas explicitly describe arrays and COCO RLE masks.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import os
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

import numpy as np
import pandas as pd

from perf_analytics.config.corpus import IMAGE_ID_COLUMNS, image_relative_path, validate_image_records

KEYS = list(IMAGE_ID_COLUMNS)
DETECTION_COLUMNS = KEYS + ["detection_id", "prompt", "bbox", "segmentation_score", "mask_rle"]
PARAMETER_COLUMNS = ("pred_pose_raw", "body_pose_params", "hand_pose_params", "scale_params",
                     "shape_params", "expr_params", "pred_joint_coords", "pred_global_rots", "mhr_model_params")
POSE_COLUMNS = KEYS + ["detection_id", "pose_status", "pose_error", "stage_status", "label_source",
                       "pred_keypoints_2d", "pred_keypoints_3d", "pred_cam_t", "global_rot",
                       "focal_length", "bbox_area_fraction", "kp_out_of_frame_ratio"] + list(PARAMETER_COLUMNS)


@dataclass
class PoseDataset:
    images: pd.DataFrame
    detections: pd.DataFrame
    poses: pd.DataFrame
    metadata: dict


def validate_dataset(dataset: PoseDataset) -> None:
    """Check uniqueness, foreign keys, person correspondence and pose shapes."""
    images, detections, poses = dataset.images, dataset.detections, dataset.poses
    validate_image_records(images)
    if dataset.metadata.get("schema_version") != 3:
        raise ValueError("Unsupported pose schema_version")
    if dataset.metadata.get("stage") not in {"masks", "poses"}:
        raise ValueError("Unknown dataset stage")
    if not dataset.metadata.get("dataset_version"):
        raise ValueError("Missing dataset_version")
    for table, columns in [(detections, DETECTION_COLUMNS), (poses, POSE_COLUMNS)]:
        if set(columns) - set(table.columns):
            raise ValueError("Missing dataset columns")
        if table[KEYS + ["detection_id"]].isna().any().any():
            raise ValueError("Missing detection identity")
        if table.duplicated(KEYS + ["detection_id"]).any():
            raise ValueError("Duplicate detection identity")
        joined = table.merge(images[KEYS], on=KEYS, how="left", validate="many_to_one", indicator=True)
        if not joined["_merge"].eq("both").all():
            raise ValueError("Detection references unknown image")
    for box in detections.bbox:
        box = np.asarray(box)
        if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
            raise ValueError("Expected finite positive xyxy box")
    if not detections.prompt.isin(["person", "screen"]).all():
        raise ValueError("Unexpected detection prompt")
    people = detections.loc[detections.prompt.eq("person"), KEYS + ["detection_id"]]
    if dataset.metadata["stage"] == "poses":
        correspondence = people.merge(poses[KEYS + ["detection_id"]], on=KEYS + ["detection_id"],
                                      how="outer", validate="one_to_one", indicator=True)
        if not correspondence["_merge"].eq("both").all():
            raise ValueError("Every person must have exactly one pose outcome")
    elif len(poses):
        raise ValueError("Mask-stage artifacts cannot contain poses")
    if not poses.pose_status.isin(["ok", "error"]).all():
        raise ValueError("Unknown pose status")
    if not poses.stage_status.isin(["on_stage", "off_stage"]).all():
        raise ValueError("Unknown stage status")
    for row in poses.loc[poses.pose_status.eq("ok")].itertuples():
        for value, shape in [(row.pred_keypoints_2d, (70, 2)), (row.pred_keypoints_3d, (70, 3)),
                             (row.pred_cam_t, (3,)), (row.global_rot, (3,))]:
            array = np.asarray(value)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"Invalid successful pose array; expected {shape}")


# Variable-length Arrow lists avoid Parquet's nullable fixed-size-list limitations.
# Successful pose shapes are enforced by validate_dataset, including after reading.
ARRAY_SHAPES = {"bbox": (4,), "pred_keypoints_2d": (70, 2),
                "pred_keypoints_3d": (70, 3), "pred_cam_t": (3,), "global_rot": (3,)}
IDENTITY_FIELDS = [pa.field(key, pa.string(), nullable=False) for key in KEYS]
DETECTION_SCHEMA = pa.schema(IDENTITY_FIELDS + [
    pa.field("detection_id", pa.int64(), nullable=False),
    pa.field("prompt", pa.string(), nullable=False),
    pa.field("bbox", pa.list_(pa.float64()), nullable=False),
    pa.field("segmentation_score", pa.float64()),
    pa.field("mask_rle", pa.struct([pa.field("size", pa.list_(pa.int64())),
                                      pa.field("counts", pa.string())])),
])
POSE_SCHEMA = pa.schema(IDENTITY_FIELDS + [
    pa.field("detection_id", pa.int64(), nullable=False),
    *[pa.field(name, pa.string()) for name in ("pose_status", "pose_error", "stage_status", "label_source")],
    pa.field("pred_keypoints_2d", pa.list_(pa.list_(pa.float64()))),
    pa.field("pred_keypoints_3d", pa.list_(pa.list_(pa.float64()))),
    pa.field("pred_cam_t", pa.list_(pa.float64())),
    pa.field("global_rot", pa.list_(pa.float64())),
    *[pa.field(name, pa.float64()) for name in ("focal_length", "bbox_area_fraction", "kp_out_of_frame_ratio")],
    *[pa.field(name, pa.struct([pa.field("values", pa.list_(pa.float64())),
                                pa.field("shape", pa.list_(pa.int64()))])) for name in PARAMETER_COLUMNS],
])


def _table(frame, schema):
    records = frame.to_dict(orient="records")
    for row in records:
        for key, value in row.items():
            if key in PARAMETER_COLUMNS:
                row[key] = (None if value is None or np.isscalar(value) else
                            {"values": np.asarray(value).ravel().tolist(), "shape": list(np.shape(value))})
            elif key in ARRAY_SHAPES:
                row[key] = None if value is None or np.isscalar(value) else np.asarray(value).tolist()
            elif value is pd.NA or (isinstance(value, float) and np.isnan(value)):
                row[key] = None
    return pa.Table.from_pylist(records, schema=schema)


def image_result_path(stage_directory, performance_id, img_name):
    """Keep the complete image filename: a.jpg and a.png must not collide."""
    relative = image_relative_path(performance_id, img_name)
    return Path(stage_directory) / relative.parent / (relative.name + ".parquet")


def _atomic_parquet(table, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=".writing-", suffix=".tmp", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        pq.write_table(table, temporary, compression="zstd")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


POSE_FILE_SCHEMA = pa.schema(list(DETECTION_SCHEMA) +
                            [field for field in POSE_SCHEMA if field.name not in KEYS + ["detection_id"]])


def save_image_result(dataset: PoseDataset, path, *, replace=False):
    """Atomically write one image's rows, status and provenance in one file.

    Pose files include source detections (including screens) and nullable pose
    columns. Empty images have zero rows but retain their outcome in metadata.
    """
    validate_dataset(dataset)
    if len(dataset.images) != 1:
        raise ValueError("An image result must contain exactly one image")
    path = Path(path)
    if path.exists() and not replace:
        raise FileExistsError(path)
    if dataset.metadata["stage"] == "masks":
        table = _table(dataset.detections, DETECTION_SCHEMA)
    else:
        rows = dataset.detections.merge(dataset.poses, on=KEYS + ["detection_id"],
                                        how="left", validate="one_to_one")
        table = _table(rows, POSE_FILE_SCHEMA)
    image_record = json.loads(dataset.images.to_json(orient="records", double_precision=15))[0]
    metadata = {b"pose_dataset": json.dumps(dataset.metadata).encode(),
                b"image_record": json.dumps(image_record).encode()}
    _atomic_parquet(table.replace_schema_metadata(metadata), path)


def _restore_arrays(frame):
    for column, shape in ARRAY_SHAPES.items():
        if column in frame:
            values = [None if value is None else np.asarray(value, dtype=np.float64).reshape(shape)
                      for value in frame[column]]
            frame[column] = pd.Series(values, index=frame.index, dtype=object)
    for column in PARAMETER_COLUMNS:
        if column in frame:
            values = [None if value is None else
                      np.asarray(value["values"], dtype=np.float64).reshape(value["shape"])
                      for value in frame[column]]
            frame[column] = pd.Series(values, index=frame.index, dtype=object)
    return frame


def _restore_scalar_types(frame):
    """Preserve Arrow numeric types even for empty or entirely null image tables."""
    for column in ("segmentation_score", "focal_length", "bbox_area_fraction", "kp_out_of_frame_ratio"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
    return frame


def load_image_result(path) -> PoseDataset:
    from perf_analytics import provenance as artifact_files
    table = pq.ParquetFile(artifact_files.resolve(path)).read()
    metadata = json.loads(table.schema.metadata[b"pose_dataset"])
    image = json.loads(table.schema.metadata[b"image_record"])
    schema = DETECTION_SCHEMA if metadata["stage"] == "masks" else POSE_FILE_SCHEMA
    if not table.schema.equals(schema, check_metadata=False):
        raise ValueError("Unexpected image-result Parquet schema")
    frame = _restore_arrays(pd.DataFrame(table.to_pylist(), columns=schema.names))
    detections = frame[DETECTION_COLUMNS].copy()
    if metadata["stage"] == "masks":
        poses = pd.DataFrame(columns=POSE_COLUMNS)
    else:
        poses = frame.loc[frame.prompt.eq("person"), POSE_COLUMNS].copy()
    detections = _restore_scalar_types(detections)
    poses = _restore_scalar_types(poses)
    images = pd.DataFrame([image])
    for column in ("n_detections", "n_people"):
        if column in images:
            images[column] = images[column].astype("Int64")
    result = PoseDataset(images, detections, poses, metadata)
    validate_dataset(result)
    return result


def save_manifest(records, metadata, root):
    """Write the input manifest once; processing outcomes live in image files."""
    root = Path(root)
    validate_image_records(records)
    manifest = root / "images.parquet"
    if manifest.exists():
        previous = pd.read_parquet(manifest)
        if previous[KEYS].to_dict("records") != records[KEYS].to_dict("records"):
            raise ValueError("Image manifest changed")
    else:
        _atomic_parquet(pa.Table.from_pandas(records, preserve_index=False), manifest)
    # Config/checksum compatibility is checked by the extraction orchestrator.
    if not (root / "metadata.json").exists():
        with (root / "metadata.json").open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2)


def save_pose_dataset(dataset: PoseDataset, output, *, replace=False):
    """Convenience writer splitting a dataset into one file per image."""
    validate_dataset(dataset)
    output = Path(output)
    paths = [image_result_path(output, *identity) for identity in
             dataset.images[KEYS].itertuples(index=False, name=None)]
    if not replace and any(path.exists() for path in paths):
        raise FileExistsError(output)
    save_manifest(dataset.images, dataset.metadata, output.parent)
    for index, path in enumerate(paths):
        image = dataset.images.iloc[[index]]
        def select(frame):
            return frame.loc[(frame.performance_id == image.iloc[0].performance_id) &
                             (frame.img_name == image.iloc[0].img_name)].copy()
        save_image_result(PoseDataset(image, select(dataset.detections), select(dataset.poses), dataset.metadata),
                          path, replace=replace)


def load_pose_dataset(path, *, records=None) -> PoseDataset:
    """Assemble image files in manifest order; fail if any expected image is missing."""
    from perf_analytics import provenance as artifact_files
    path = artifact_files.resolve(path)
    if records is None:
        records = pd.read_parquet(artifact_files.resolve(path.parent / "images.parquet"))
    validate_image_records(records)
    if records.empty:
        raise ValueError("Image manifest is empty")
    parts = [load_image_result(image_result_path(path, *identity))
             for identity in records[KEYS].itertuples(index=False, name=None)]
    result = PoseDataset(*(pd.concat([getattr(part, name) for part in parts], ignore_index=True)
                           for name in ("images", "detections", "poses")), parts[0].metadata.copy())
    for part in parts:
        for key in ("schema_version", "dataset_version", "config", "source_sha256", "stage"):
            if part.metadata.get(key) != result.metadata.get(key):
                raise ValueError(f"Incompatible image-result metadata: {key}")
    if result.images[KEYS].to_dict("records") != records[KEYS].to_dict("records"):
        raise ValueError("Image-result identities do not match the manifest")
    result.detections = _restore_scalar_types(result.detections)
    result.poses = _restore_scalar_types(result.poses)
    result.metadata["image_provenance"] = [part.metadata for part in parts]
    validate_dataset(result)
    return result


def visualization_outputs(dataset: PoseDataset, performance_id: str, img_name: str) -> list[dict]:
    """Construct existing skeleton-visualiser inputs without opaque model dictionaries."""
    poses = dataset.poses.loc[(dataset.poses.performance_id == performance_id) &
                              (dataset.poses.img_name == img_name) & dataset.poses.pose_status.eq("ok")]
    records = poses.merge(dataset.detections[KEYS + ["detection_id", "bbox"]],
                          on=KEYS + ["detection_id"], validate="one_to_one")
    return records[["bbox", "pred_keypoints_2d"]].to_dict(orient="records")
