"""Study image selection; independent of either pose extraction pipeline."""
from perf_analytics.config.corpus import validate_image_records
from perf_analytics.stage_space.artifacts import ReconstructionManifest


PERFORMANCE_PHOTO_LABEL = "a photo of a performance"
PUBLIC_PHOTO_LABEL = "a photo of the public"


def filter_performance_photos(records, classifications):
    """Select performance photos before sampling, joining on compound image IDs.

    Missing predictions are excluded and reported separately from public photos.
    Return eligible original rows in input order and per-performance coverage.
    No confidence threshold or pose-dependent exclusion is applied.
    """
    records = validate_image_records(records)
    classifications = validate_image_records(classifications)
    if "predicted_label" not in classifications:
        raise ValueError("Classification records need predicted_label")
    labels = classifications.predicted_label
    unexpected = labels.dropna().loc[~labels.dropna().isin(
        [PERFORMANCE_PHOTO_LABEL, PUBLIC_PHOTO_LABEL])].unique()
    if len(unexpected):
        raise ValueError(f"Unexpected photo classification labels: {unexpected.tolist()}")
    keys = ["performance_id", "img_name"]
    # Merge only labels so classifier metadata cannot replace image metadata.
    joined = records[keys].merge(
        classifications[keys + ["predicted_label"]],
        on=keys, how="left", sort=False, validate="one_to_one",
    )
    performance = joined.predicted_label.eq(PERFORMANCE_PHOTO_LABEL)
    coverage = joined[keys[:1]].assign(
        metadata_images=1,
        performance_images=performance.astype(int),
        public_images=joined.predicted_label.eq(PUBLIC_PHOTO_LABEL).astype(int),
        unclassified_images=joined.predicted_label.isna().astype(int),
    ).groupby("performance_id", sort=False, as_index=False).sum()
    return records.iloc[performance.to_numpy()].copy(), coverage


def make_manifest(records, *, reconstruction_id, max_images=30, random_state=42):
    """Freeze eligible rows in input order, with the notebook's capped sampling.

    The caller supplies the already eligible corpus selection. This does not
    reclassify photographs or infer eligibility from available pose detections.
    A cap of None freezes a historical ordered selection without resampling.
    """
    records = validate_image_records(records)
    if max_images is not None and (type(max_images) is not int or max_images < 1):
        raise ValueError("max_images must be a positive integer or None")
    if records.empty or records.performance_id.nunique() != 1:
        raise ValueError("Select exactly one performance before making a manifest")
    selected = records
    if max_images is not None and len(records) > max_images:
        selected = records.sample(n=max_images, random_state=random_state)
    return ReconstructionManifest(selected.reset_index(drop=True), {
        "schema_version": 1, "reconstruction_id": reconstruction_id,
        "selection": {"max_images": max_images, "random_state": random_state,
                      "eligible_images": len(records), "ordering": "input_order_or_pandas_sample_order"},
        "preprocessing": {"mode": "balanced", "image_resolution": 512, "patch_size": 16},
        "coordinates": {"extrinsic": "w2c_OpenCV", "world_units": "reconstruction_units_not_metres",
                        "stage_alignment": None},
    }).validate()
