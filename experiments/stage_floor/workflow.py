"""Project publication poses and optionally reconstruct a frozen image selection."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from perf_analytics.config.corpus import IMAGE_ID_COLUMNS, image_path
from perf_analytics.config.paths import CRDL_IMAGES_FOLDER
from perf_analytics.stage_space.artifacts import validate_scene, save_reconstruction
from perf_analytics.stage_space.projection import project_actor_positions

from experiments.stage_floor.notebook_config import POLICIES

KEYS = list(IMAGE_ID_COLUMNS)


def legacy_forward_directions(rotations):
    """Historical R(ZYX Euler radians) @ +Z, followed by a Z sign flip."""
    if not len(rotations):
        return []
    angles = np.stack(rotations)
    if angles.shape != (len(rotations), 3):
        raise ValueError("Expected ZYX Euler rotations of shape (N, 3)")
    z, y, x = angles.T
    cz, sz, cy, sy, cx, sx = np.cos(z), np.sin(z), np.cos(y), np.sin(y), np.cos(x), np.sin(x)
    return list(np.stack([cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, -cy * cx], axis=1))


def prepare_projection_inputs(source, manifest, *, policy):
    """Join by compound image keys, preserve manifest order and record exclusions."""
    source.validate()
    manifest.validate()
    if policy not in POLICIES:
        raise ValueError(f"Unknown pose policy: {policy}")
    settings = POLICIES[policy]
    # A source may cover a superset, but every reconstruction image needs an
    # explicit source outcome. Readers supply unprocessed/unknown placeholders.
    coverage = manifest.images[KEYS].merge(source.images, on=KEYS, how="left",
                                          validate="one_to_one", indicator=True)
    if not coverage._merge.eq("both").all():
        raise ValueError("Pose source lacks image outcomes for reconstruction images")
    for column in ("img_width", "img_height"):
        if column in source.images:
            actual = pd.to_numeric(coverage[column], errors="raise").to_numpy(dtype=float)
            expected = manifest.images[column].to_numpy(dtype=float)
            if np.any(np.isfinite(actual) & (actual != expected)):
                raise ValueError(f"Pose/reconstruction original image dimension mismatch: {column}")
    poses = source.poses.copy()
    selected = poses.pose_status.eq("ok")
    if settings["stage_status"] is not None:
        selected &= poses.stage_status.eq(settings["stage_status"])
    if settings["score_column"]:
        selected &= pd.to_numeric(poses[settings["score_column"]], errors="raise").fillna(0) > settings["score_gt"]
    poses["selected"] = selected
    groups = {key: frame for key, frame in poses.groupby(KEYS, sort=False)}
    rows = []
    for position, (_, image) in enumerate(manifest.images.iterrows()):
        group = groups.get(tuple(image[KEYS]), poses.iloc[:0])
        accepted = group.loc[group.selected]
        rows.append({**image.to_dict(), "pose_image_status": coverage.iloc[position].get("pose_status", "unknown"),
                     "source_kind": source.metadata["source_kind"], "source_version": source.metadata["source_version"],
                     "detection_ids": accepted.detection_id.tolist(),
                     "bboxes": accepted.bbox.tolist(),
                     "pred_keypoints_2d": accepted.pred_keypoints_2d.tolist(),
                     "pred_keypoints_3d": accepted.pred_keypoints_3d.tolist(),
                     "forward_direction": legacy_forward_directions(accepted.global_rot.tolist()),
                     "pose_outcomes": group[["detection_id", "pose_status", "pose_error", "stage_status", "label_source",
                                              "legacy_score", "segmentation_score", "selected"]].to_dict("records")})
    return pd.DataFrame(rows)


def project_source(source, predictions, manifest, *, policy, correspondence="embedded_manifest",
                   extrinsic_convention="w2c"):
    """Project poses using VGGT w2c matrices; c2w is explicit legacy reproduction."""
    validate_scene(predictions, manifest)
    if manifest.metadata.get("preprocessing") != {"mode": "balanced", "image_resolution": 512, "patch_size": 16}:
        raise ValueError("Legacy-equivalent projection requires balanced/512/16 preprocessing")
    inputs = prepare_projection_inputs(source, manifest, policy=policy)
    result, summary = project_actor_positions(inputs, predictions, extrinsic_convention=extrinsic_convention)
    result["projection_status"] = [
        ["position_error" if position is None or not np.isfinite(position).all() else
         "scale_error" if not np.isfinite(scale) else "ok"
         for position, scale in zip(positions, scales)]
        for positions, scales in zip(result.projected_actor_positions, result.pose_scales)
    ]
    result.attrs["stage_space"] = {
        "schema_version": 2, "manifest": json.loads(manifest.to_json()),
        "correspondence": correspondence, "pose_source": source.metadata,
        "pose_policy": {"name": policy, **POLICIES[policy]},
        "projection": {"algorithm": "mhr70_depth_anchor", "algorithm_version": 2,
                       "rotation_extrinsic_convention": extrinsic_convention,
                       "axis_adapter": np.eye(3).tolist(), "forward_direction": "ZYX_plus_Z_then_Z_flip",
                       "scale_window": 5, "min_scale": 0.001, "max_scale": 100.0,
                       "scale_imputation": ["image_median", "performance_median"],
                       "world_units": "reconstruction_units_not_metres", "stage_alignment": None},
        "scale_imputation_summary": summary,
    }
    return result


def reconstruct(manifest, model, output, *, checkpoint, corpus_root=CRDL_IMAGES_FOLDER, run=None):
    """Run VGGT only for frozen manifest rows and save their identities atomically.

    ``run`` can inject a small inference substitute for validation. The caller
    initializes the real model explicitly; pose models are never involved.
    """
    manifest.validate()
    if Path(output).exists():
        raise FileExistsError(output)
    if manifest.metadata.get("preprocessing") != {"mode": "balanced", "image_resolution": 512, "patch_size": 16}:
        raise ValueError("This runner supports balanced/512/16 preprocessing")
    if run is None:
        from perf_analytics.stage_space.vggt import run_model
        run = run_model
    paths = [str(image_path(*identity, corpus_root=corpus_root)) for identity in
             manifest.images[KEYS].itertuples(index=False, name=None)]
    predictions = run(image_paths=paths, model=model, image_resolution=512)
    # Keep the immutable image selection; enrich a copy with model provenance.
    from perf_analytics.stage_space.artifacts import ReconstructionManifest
    saved = ReconstructionManifest(manifest.images.copy(), {
        **manifest.metadata, "model": {"name": "VGGT-Omega", "checkpoint": str(checkpoint)}})
    save_reconstruction(predictions, saved, output)
    return predictions
