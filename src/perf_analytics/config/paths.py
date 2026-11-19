"""Portable artifact locations from .env or explicit environment overrides."""
from pathlib import Path
from perf_analytics.config.settings import REPOSITORY_ROOT, get_setting
from perf_analytics import provenance as artifact_files


def _path(name, default):
    return artifact_files.resolve(Path(get_setting(name, str(default))).expanduser())

DATASET_FOLDER = _path("STAGE_OCCUPATION_DATA_ROOT", REPOSITORY_ROOT / "data/local")
CRDL_CORPUS_FOLDER = _path("STAGE_OCCUPATION_CORPUS_ROOT", DATASET_FOLDER / "CRDL")
CRDL_IMAGES_FOLDER = _path("STAGE_OCCUPATION_IMAGES_ROOT", CRDL_CORPUS_FOLDER / "images")
CRDL_METADATA_FOLDER = _path("STAGE_OCCUPATION_METADATA_ROOT", CRDL_CORPUS_FOLDER / "metadata")
CRDL_IMGS_METADATA = CRDL_METADATA_FOLDER / "crdl_img_metadata.csv"
CRDL_PERFS_METADATA = CRDL_METADATA_FOLDER / "crdl_perfs_metadata.xlsx"
CRDL_RESULTS_FOLDER = CRDL_CORPUS_FOLDER / "results"
CRDL_EXPERIMENTS_FOLDER = CRDL_RESULTS_FOLDER / "experiments"
CRDL_POSE_DATASET = _path("STAGE_OCCUPATION_POSE_DATASET", CRDL_RESULTS_FOLDER / "pose_dataset")
CRDL_PERF_VS_PUBLIC = CRDL_EXPERIMENTS_FOLDER / "perf_vs_public"
CRDL_METADATA_AUDIT = CRDL_EXPERIMENTS_FOLDER / "metadata_audit"
CRDL_STAGE_OCCUPATION = _path("STAGE_OCCUPATION_ARTIFACT_ROOT", REPOSITORY_ROOT / "results/generated/stage_occupation")
OUTPUT_ROOT = _path("STAGE_OCCUPATION_OUTPUT_ROOT", REPOSITORY_ROOT / "outputs/stage_occupation")
RESULTS_FOLDER = _path("STAGE_OCCUPATION_LEGACY_RESULTS", DATASET_FOLDER / "results")
