"""Per-image files and retries for the configured extraction specification."""
from contextlib import contextmanager
from collections import Counter
from dataclasses import dataclass, field
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from perf_analytics.config.paths import CRDL_IMAGES_FOLDER
from perf_analytics.config.corpus import validate_image_records
from perf_analytics.poses.artifacts import PoseDataset, image_result_path, load_image_result, save_image_result
from experiments.pose_dataset.workflow import extract_masks, extract_poses

KEYS = ["performance_id", "img_name"]


@contextmanager
def version_lock(root):
    """Fail rather than permit concurrent extraction writers in the same version."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".extraction.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another extraction is writing this dataset version") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def check_compatible(saved, requested):
    """Config and source contents define a version; code changes are recorded per attempt."""
    for key in ("schema_version", "dataset_version", "config", "source_sha256"):
        if saved.get(key) != requested.get(key):
            raise ValueError(f"Dataset specification changed ({key}); choose a new dataset_version")


def initialize_version(root, metadata, *, resume=False):
    path = Path(root) / "metadata.json"
    if path.exists():
        check_compatible(json.loads(path.read_text()), metadata)
        if not resume:
            raise FileExistsError("Dataset version exists; use --resume to skip successes and retry failures")
    else:
        # Exclusive creation; callers hold version_lock.
        with path.open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2)



@dataclass
class ExtractionSummary:
    """Constant-size aggregate; arrays and per-image provenance stay on disk."""
    n_images: int = 0
    processed: int = 0
    reused: int = 0
    n_detections: int = 0
    n_poses: int = 0
    mask_status: Counter = field(default_factory=Counter)
    pose_status: Counter = field(default_factory=Counter)
    person_pose_status: Counter = field(default_factory=Counter)

    def as_dict(self):
        return {name: dict(value) if isinstance(value, Counter) else value
                for name, value in vars(self).items()}

    def add(self, part, *, reused):
        self.n_images += 1
        self.reused += int(reused)
        self.processed += int(not reused)
        self.n_detections += len(part.detections)
        self.n_poses += len(part.poses)
        self.mask_status.update(part.images.mask_status)
        if "pose_status" in part.images:
            self.pose_status.update(part.images.pose_status)
        self.person_pose_status.update(part.poses.pose_status)


def _check_image(part, metadata, identity, stage):
    check_compatible(part.metadata, metadata)
    if part.metadata.get("stage") != stage:
        raise ValueError(f"Expected {stage} image result")
    if len(part.images) != 1 or tuple(part.images.iloc[0][KEYS]) != identity:
        raise ValueError("Image file identity does not match its path")


def validate_mask_inputs(records, metadata, root):
    """Preflight one mask file at a time; never collect the mask corpus."""
    for identity in tqdm(records[KEYS].itertuples(index=False, name=None), total=len(records),
                         desc="Validating mask files", unit="image"):
        part = load_image_result(image_result_path(Path(root) / "masks", *identity))
        _check_image(part, metadata, identity, "masks")
        del part


def _mask_fingerprint(dataset):
    records = dataset.detections.to_dict(orient="records")
    for row in records:
        row["bbox"] = row["bbox"].tolist()
    image = dataset.images.iloc[0]
    value = {"detections": records, "mask_status": image.mask_status,
             "width": None if pd.isna(image.img_width) else float(image.img_width),
             "height": None if pd.isna(image.img_height) else float(image.img_height)}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()



def run_masks(records, detect, metadata, root, *, corpus_root=CRDL_IMAGES_FOLDER, prepare=None):
    """Process/reuse one image at a time and retain only aggregate counts."""
    if records.empty:
        raise ValueError("Cannot extract an empty sample")
    validate_image_records(records)
    summary = ExtractionSummary()
    prepared = False
    for _, row in tqdm(records.iterrows(), total=len(records), desc="Extracting masks", unit="image"):
        identity = tuple(row[key] for key in KEYS)
        image_file = image_result_path(Path(root) / "masks", *identity)
        part = None
        if image_file.exists():
            part = load_image_result(image_file)
            _check_image(part, metadata, identity, "masks")
        reused = part is not None and part.images.iloc[0].mask_status == "ok"
        if not reused:
            if prepare is not None and not prepared:
                prepare()
                prepared = True
            sample = row.to_frame().T.reset_index(drop=True)
            part = extract_masks(sample, detect, metadata, corpus_root=corpus_root)
            save_image_result(part, image_file, replace=True)
        summary.add(part, reused=reused)
        del part
    return summary


def run_poses(records, infer, decode_mask, label_people, keypoint_indices, metadata, root,
              *, corpus_root=CRDL_IMAGES_FOLDER):
    """Read one mask result, reuse or infer poses, save, and release both tables.

    keypoint_indices may be a callable so model metadata is imported only when
    a person needs inference. Existing source fingerprints and files are unchanged.
    """
    if records.empty:
        raise ValueError("Cannot extract an empty sample")
    validate_image_records(records)
    summary = ExtractionSummary()
    resolved_indices = None
    for identity in tqdm(records[KEYS].itertuples(index=False, name=None), total=len(records),
                         desc="Extracting poses", unit="image"):
        source = load_image_result(image_result_path(Path(root) / "masks", *identity))
        _check_image(source, metadata, identity, "masks")
        fingerprint = _mask_fingerprint(source)
        image_file = image_result_path(Path(root) / "poses", *identity)
        part = None
        if image_file.exists():
            part = load_image_result(image_file)
            _check_image(part, metadata, identity, "poses")
        reused = (part is not None and part.images.iloc[0].pose_status in {"ok", "no_people"}
                  and part.metadata.get("upstream_sha256") == fingerprint)
        if not reused:
            needs_inference = (source.images.iloc[0].mask_status == "ok"
                               and source.detections.prompt.eq("person").any())
            if resolved_indices is None and (needs_inference or not callable(keypoint_indices)):
                resolved_indices = list(keypoint_indices() if callable(keypoint_indices) else keypoint_indices)
            part = extract_poses(source, infer, decode_mask, label_people, resolved_indices or [],
                                 corpus_root=corpus_root)
            part.metadata["upstream_sha256"] = fingerprint
            part.metadata["pose_provenance"] = deepcopy(metadata)
            save_image_result(part, image_file, replace=True)
        summary.add(part, reused=reused)
        del part, source
    return summary
