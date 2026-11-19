from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from perf_analytics.config.paths import CRDL_IMAGES_FOLDER

# The image identifier is its complete img_name (including extension), scoped to
# a performance. A filename alone never identifies an image across performances.
IMAGE_ID_COLUMNS = ("performance_id", "img_name")


def image_relative_path(performance_id: str, img_name: str) -> Path:
    """Return the corpus-relative path identified by a performance and image name."""
    if not isinstance(performance_id, str) or not performance_id.strip():
        raise ValueError("performance_id must be a non-empty string")
    if not isinstance(img_name, str) or not img_name.strip():
        raise ValueError("img_name must be a non-empty string")

    relative_path = Path(performance_id) / img_name
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Image identity escapes the corpus: {relative_path}")
    return relative_path


def image_path(
    performance_id: str,
    img_name: str,
    corpus_root: Path = CRDL_IMAGES_FOLDER,
) -> Path:
    """Resolve a corpus image path from its stable compound identity."""
    return Path(corpus_root) / image_relative_path(performance_id, img_name)


def image_key(performance_id: str, img_name: str) -> str:
    """Return a portable string key for an image within the corpus."""
    return image_relative_path(performance_id, img_name).as_posix()


def image_identity(relative_path: str | Path) -> tuple[str, str]:
    """Split a corpus-relative image path into performance ID and image name."""
    path = Path(relative_path)
    if path.is_absolute() or len(path.parts) < 2 or ".." in path.parts:
        raise ValueError(f"Expected a corpus-relative image path: {relative_path}")
    return path.parent.as_posix(), path.name


def validate_image_records(
    records: pd.DataFrame,
    *,
    require_exists: bool = False,
    show_progress: bool = False,
    corpus_root: Path = CRDL_IMAGES_FOLDER,
) -> pd.DataFrame:
    """Validate unique (performance_id, img_name) pairs.

    Return a copy without adding derived columns.
    Set show_progress to display progress during image-existence checks.
    """
    keys = list(IMAGE_ID_COLUMNS)

    missing = set(keys) - set(records.columns)
    if missing:
        raise ValueError(f"Missing identity columns: {sorted(missing)}")

    validated = records.copy()

    for performance_id, img_name in validated[keys].itertuples(
        index=False, name=None
    ):
        image_relative_path(performance_id, img_name)

    duplicates = validated.duplicated(keys, keep=False)
    if duplicates.any():
        examples = validated.loc[duplicates, keys].head(10)
        raise ValueError(
            "Duplicate image identities:\n"
            f"{examples.to_string(index=False)}"
        )

    if require_exists:
        missing_paths = []

        identities = validated[keys].itertuples(index=False, name=None)
        if show_progress:
            from tqdm.auto import tqdm
            identities = tqdm(identities, total=len(validated), desc="Validating image paths", unit="image")

        for performance_id, img_name in identities:
            path = image_path(
                performance_id,
                img_name,
                corpus_root=corpus_root,
            )
            if not path.is_file():
                missing_paths.append(path)

        if missing_paths:
            raise FileNotFoundError(
                f"Missing {len(missing_paths)} images: "
                f"{missing_paths[:10]}"
            )

    return validated


def image_paths(
    records: Iterable[tuple[str, str]],
    corpus_root: Path = CRDL_IMAGES_FOLDER,
) -> list[Path]:
    """Build corpus image paths from ``(performance_id, img_name)`` pairs."""
    return [
        image_path(performance_id, img_name, corpus_root=corpus_root)
        for performance_id, img_name in records
    ]
