"""Ordered, self-describing VGGT reconstructions, without model dependencies."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from perf_analytics.config.corpus import validate_image_records

MANIFEST_KEY = "stage_space_manifest_json"


@dataclass
class ReconstructionManifest:
    images: pd.DataFrame
    metadata: dict

    def validate(self):
        validate_image_records(self.images)
        if self.images.empty or self.images.performance_id.nunique() != 1:
            raise ValueError("A reconstruction needs images from exactly one performance")
        for column in ("img_width", "img_height"):
            if column not in self.images:
                raise ValueError(f"Missing original image dimension: {column}")
            values = self.images[column].to_numpy(dtype=float)
            if not (np.isfinite(values) & (values > 0) & (values == np.floor(values))).all():
                raise ValueError(f"Invalid original image dimensions: {column}")
        if self.metadata.get("schema_version") != 1 or not self.metadata.get("reconstruction_id"):
            raise ValueError("Missing reconstruction ID or unsupported manifest schema")
        return self

    def to_json(self):
        self.validate()
        return json.dumps({"metadata": self.metadata,
                           "images": json.loads(self.images.to_json(orient="records", double_precision=15))},
                          allow_nan=False)

    @classmethod
    def from_json(cls, value):
        content = json.loads(value)
        return cls(pd.DataFrame(content["images"]), content["metadata"]).validate()


def save_manifest(manifest, path):
    """Write an immutable ordered image selection before running inference."""
    value = manifest.to_json()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(value + "\n")


def load_manifest(path):
    return ReconstructionManifest.from_json(Path(path).read_text(encoding="utf-8"))


def validate_scene(predictions, manifest):
    manifest.validate()
    count = len(manifest.images)
    points = np.asarray(predictions["world_points_from_depth"])
    extrinsic = np.asarray(predictions["extrinsic"])
    if points.ndim != 4 or points.shape[-1] != 3 or len(points) != count:
        raise ValueError("World-point frame count/shape differs from reconstruction manifest")
    if extrinsic.shape not in {(count, 3, 4), (count, 4, 4)}:
        raise ValueError("Extrinsic frame count/shape differs from reconstruction manifest")
    for key in ("depth", "depth_conf", "intrinsic", "images"):
        if key in predictions and len(predictions[key]) != count:
            raise ValueError(f"{key} frame count differs from reconstruction manifest")
    if "img_names" in predictions and list(predictions["img_names"]) != manifest.images.img_name.tolist():
        raise ValueError("Saved image order differs from reconstruction manifest")


def save_reconstruction(predictions, manifest, path):
    """Embed image identities/order and settings in the same atomic NPZ artifact.

    Existing prediction keys are retained. Floating arrays follow the legacy
    float32 saver; string IDs are non-object NumPy arrays (allow_pickle=False).
    Existing output files are not overwritten.
    """
    validate_scene(predictions, manifest)
    arrays = {key: value.astype(np.float32) if np.issubdtype(value.dtype, np.floating) else value
              for key, value in predictions.items()
              if isinstance(value, np.ndarray) and key not in {"img_names", MANIFEST_KEY}}
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError("Object arrays are not supported in reconstruction artifacts")
    arrays["img_names"] = np.asarray(manifest.images.img_name.tolist(), dtype=str)
    arrays[MANIFEST_KEY] = np.asarray(manifest.to_json())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, **arrays)
        # A hard link publishes the complete file and fails if a writer won the race.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_reconstruction(path, *, legacy_manifest=None):
    """Read new NPZs, or old NPZs with an explicitly supplied ordered manifest.

    Legacy order cannot be established from equal frame counts. Supplying the
    manifest asserts historical correspondence; this limitation is recorded.
    """
    with np.load(path, allow_pickle=False) as saved:
        predictions = {key: saved[key] for key in saved.files if key != MANIFEST_KEY}
        if MANIFEST_KEY in saved:
            manifest = ReconstructionManifest.from_json(str(saved[MANIFEST_KEY].item()))
            if legacy_manifest is not None and manifest.to_json() != legacy_manifest.to_json():
                raise ValueError("Supplied manifest conflicts with the embedded reconstruction manifest")
            correspondence = "embedded_manifest"
        else:
            if legacy_manifest is None:
                raise ValueError("Legacy reconstruction requires an explicit ordered image manifest")
            manifest = legacy_manifest
            correspondence = "caller_supplied_legacy_order_unverifiable"
    validate_scene(predictions, manifest)
    return predictions, manifest, correspondence
