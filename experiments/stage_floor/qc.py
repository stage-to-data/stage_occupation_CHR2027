"""Study-specific, CPU-only diagnostics for saved reconstructions and prior QC.

Cross-view checks use w2c cameras, positive camera-Z depth, and inference-canvas
pixels (including padding). Scores are proxies, not probabilities or ground truth.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from perf_analytics.stage_space.artifacts import MANIFEST_KEY, ReconstructionManifest


@dataclass(frozen=True)
class QCSettings:
    pixel_stride: int = 32
    confidence_percentile: float = 20.0
    relative_depth_tolerance: float = 0.05
    border_pixels: int = 4
    edge_support_fraction: float = 0.02
    edge_min_points: int = 8
    minimum_support_views: int = 2

    def validate(self):
        for name in ('pixel_stride', 'edge_min_points', 'minimum_support_views'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.border_pixels) is not int or self.border_pixels < 0:
            raise ValueError('border_pixels must be a nonnegative integer')
        if not 0 <= self.confidence_percentile < 100:
            raise ValueError('confidence_percentile must be in [0, 100)')
        if not 0 < self.relative_depth_tolerance < 1 or not 0 <= self.edge_support_fraction <= 1:
            raise ValueError('Invalid depth tolerance or edge support fraction')
        return self

    def cache_key(self):
        return json.dumps({'metrics_version': 1, **asdict(self.validate())}, sort_keys=True)


# Threshold directions are fixed before calibration; body-scale measurements are
# intentionally excluded because the legacy projection pickle contains accepted scenes only.
FEATURE_DIRECTIONS = {
    'finite_positive_depth_fraction': 'higher',
    'confidence_median': 'higher',
    'point_multiview_support_fraction': 'higher',
    'frame_support_fraction_q10': 'higher',
    'largest_view_component_fraction': 'higher',
    'isolated_view_fraction': 'lower',
    'pair_relative_depth_error_median': 'lower',
}


def read_manual_assessments(path):
    from perf_analytics import provenance as artifact_files
    frame = pd.read_csv(artifact_files.resolve(path), sep='\t')
    required = {'performance_id', 'quality_score'}
    if not required.issubset(frame.columns):
        raise ValueError('Manual assessment file needs performance_id and quality_score')
    if frame.performance_id.isna().any() or frame.performance_id.duplicated().any():
        raise ValueError('Missing or duplicate manual performance identity')
    if not frame.quality_score.isin([0, 1, 2]).all():
        raise ValueError('Manual quality scores must be 0, 1 or 2')
    return frame.rename(columns={'quality_score': 'manual_quality_score'})


def scene_catalogue(scene_directory, performances, manual):
    """Attach previous ratings only to exact legacy filenames, never new runs.

    Historical reviews have no artifact hashes: even exact-name matches are a
    documented filename assumption, not verified proof of artifact identity.
    """
    if performances.performance_id.isna().any() or performances.performance_id.duplicated().any():
        raise ValueError('Performance metadata must have unique nonmissing identities')
    legacy_names = {f"vggt_{pid.replace('/', '_')}.npz": pid for pid in performances.performance_id}
    if len(legacy_names) != len(performances):
        raise ValueError('Legacy performance filename collision')
    rows = []
    from perf_analytics import provenance as artifact_files
    for path in sorted(artifact_files.resolve(scene_directory).glob('*.npz')):
        pid, run_id, legacy = None, None, False
        try:
            with np.load(artifact_files.resolve(path), allow_pickle=False) as saved:
                if MANIFEST_KEY in saved.files:
                    manifest = ReconstructionManifest.from_json(str(saved[MANIFEST_KEY].item()))
                    pid = manifest.images.iloc[0].performance_id
                    run_id = manifest.metadata['reconstruction_id']
                else:
                    pid = legacy_names.get(path.name)
                    legacy = pid is not None
            status = 'ok' if pid is not None else 'unidentified_legacy_scene'
            error = None
        except Exception as exc:
            status, error = 'unreadable', str(exc)
        rows.append(dict(scene_path=str(path.resolve()), performance_id=pid,
                         reconstruction_id=run_id, legacy_label_eligible=legacy,
                         catalogue_status=status, catalogue_error=error))
    catalogue = pd.DataFrame(rows, columns=['scene_path', 'performance_id', 'reconstruction_id',
                                            'legacy_label_eligible', 'catalogue_status', 'catalogue_error'])
    catalogue = catalogue.merge(manual, on='performance_id', how='left', validate='many_to_one')
    # Notes/labels also describe the old artifact, not a newly sampled run.
    rating_columns = manual.columns.difference(['performance_id'])
    catalogue.loc[~catalogue.legacy_label_eligible, rating_columns] = np.nan
    catalogue['manual_label_scope'] = np.where(catalogue.manual_quality_score.notna(),
                                               'legacy_filename_assumption', 'not_rated_for_this_artifact')
    columns = [c for c in ['performance_id', 'year', 'location', 'period', 'validated_title'] if c in performances]
    return catalogue.merge(performances[columns], on='performance_id', how='left', validate='many_to_one')


def reconstruction_metrics(depth, confidence, extrinsic, intrinsic, settings=QCSettings()):
    """Compare source depth lifted into OTHER views; no self-reprojection score.

    Relative depth residual = |predicted target Z - target depth| / max(Z, depth).
    Points behind target depth by > tolerance are treated as possibly occluded.
    Support still uses all valid source samples as its denominator, so occluding
    every point cannot produce a perfect support score. Graph edges require mutual
    support. No photometric/static mask is inferred; performers and changing sets
    can lower consistency and must be considered during manual-label calibration.
    """
    settings.validate()
    depth = np.asarray(depth)
    confidence = np.asarray(confidence)
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if confidence.ndim == 4 and confidence.shape[-1] == 1:
        confidence = confidence[..., 0]
    if depth.ndim != 3 or confidence.shape != depth.shape:
        raise ValueError('Expected matching depth/confidence arrays (N,H,W[,1])')
    n, height, width = depth.shape
    if n < 1 or min(height, width) <= 2 * settings.border_pixels:
        raise ValueError('Empty scene or canvas smaller than the evaluation border')
    extrinsic, intrinsic = np.asarray(extrinsic), np.asarray(intrinsic)
    if extrinsic.shape not in {(n, 3, 4), (n, 4, 4)} or intrinsic.shape != (n, 3, 3):
        raise ValueError('Camera shapes/counts differ from depth frames')
    if not np.isfinite(extrinsic).all() or not np.isfinite(intrinsic).all():
        raise ValueError('Nonfinite camera matrices')
    inverse_rotation = np.linalg.inv(extrinsic[:, :3, :3])
    inverse_intrinsic = np.linalg.inv(intrinsic)
    valid_depth = np.isfinite(depth) & (depth > 0)
    if not valid_depth.any():
        raise ValueError('No finite positive depths')
    valid_confidence = np.isfinite(confidence) & valid_depth
    cutoffs = [np.percentile(confidence[i][valid_confidence[i]], settings.confidence_percentile)
               if valid_confidence[i].any() else np.inf for i in range(n)]
    yy, xx = np.mgrid[settings.border_pixels:height-settings.border_pixels:settings.pixel_stride,
                      settings.border_pixels:width-settings.border_pixels:settings.pixel_stride]
    pixels = np.column_stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    sample_depth = depth[:, yy.ravel(), xx.ravel()]
    source_valid = (valid_depth[:, yy.ravel(), xx.ravel()] & valid_confidence[:, yy.ravel(), xx.ravel()]
                    & (confidence[:, yy.ravel(), xx.ravel()] >= np.asarray(cutoffs)[:, None]))
    world = []
    for i in range(n):
        camera = (pixels @ inverse_intrinsic[i].T) * sample_depth[i, :, None]
        world.append((camera - extrinsic[i, :3, 3]) @ inverse_rotation[i].T)
    support_counts = np.zeros(source_valid.shape, dtype=int)
    pair_support = np.zeros((n, n))
    pair_counts = np.zeros((n, n), dtype=int)
    errors, overlaps, occlusions = [], [], []
    for i in range(n):
        ids = np.flatnonzero(source_valid[i])
        if not len(ids):
            continue
        for j in range(n):
            if i == j:
                continue
            camera = world[i][ids] @ extrinsic[j, :3, :3].T + extrinsic[j, :3, 3]
            projected = camera @ intrinsic[j].T
            front = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)
            uv = np.full((len(ids), 2), np.nan)
            uv[front] = projected[front, :2] / projected[front, 2:3]
            b = settings.border_pixels
            inside = front & (uv[:, 0] >= b) & (uv[:, 0] < width-b) & (uv[:, 1] >= b) & (uv[:, 1] < height-b)
            keep = np.flatnonzero(inside)
            x = np.clip(np.rint(uv[keep, 0]).astype(int), 0, width-1)
            y = np.clip(np.rint(uv[keep, 1]).astype(int), 0, height-1)
            observed = depth[j, y, x]
            target_ok = valid_confidence[j, y, x] & (confidence[j, y, x] >= cutoffs[j])
            keep, observed = keep[target_ok], observed[target_ok]
            z = camera[keep, 2]
            residual = np.abs(z-observed) / np.maximum(z, observed)
            occluded = z > observed * (1 + settings.relative_depth_tolerance)
            consistent = residual <= settings.relative_depth_tolerance
            support_counts[i, ids[keep[consistent]]] += 1
            pair_counts[i, j] = int(consistent.sum())
            pair_support[i, j] = consistent.sum() / len(ids)
            overlaps.append(len(keep) / len(ids))
            occlusions.append(float(occluded.mean()) if len(keep) else np.nan)
            if (~occluded).any():
                errors.append(float(np.median(residual[~occluded])))
    edges = (pair_counts >= settings.edge_min_points) & (pair_support >= settings.edge_support_fraction)
    edges &= edges.T
    components, labels = connected_components(edges, directed=False)
    degree = edges.sum(axis=1)
    required = min(settings.minimum_support_views, n-1)
    fractions = [float((support_counts[i][source_valid[i]] >= required).mean())
                 if source_valid[i].any() and n > 1 else np.nan for i in range(n)]
    valid_samples = int(source_valid.sum())
    supported = int(((support_counts >= required) & source_valid).sum()) if n > 1 else 0
    finite_fractions = np.asarray(fractions)[np.isfinite(fractions)]
    finite_occlusions = np.asarray(occlusions)[np.isfinite(occlusions)]
    return dict(qc_status='ok' if n > 1 else 'insufficient_views', n_images=n,
                finite_positive_depth_fraction=float(valid_depth.mean()),
                confidence_median=float(np.median(confidence[valid_confidence])) if valid_confidence.any() else np.nan,
                camera_rotation_error_max=float(np.max(np.abs(extrinsic[:, :3, :3].transpose(0, 2, 1)
                                                               @ extrinsic[:, :3, :3] - np.eye(3)))),
                sampled_valid_points=valid_samples, effective_support_views=required,
                point_multiview_support_fraction=supported/valid_samples if valid_samples and n > 1 else np.nan,
                frame_support_fraction_q10=float(np.quantile(finite_fractions, .1)) if len(finite_fractions) else np.nan,
                largest_view_component_fraction=float(np.bincount(labels).max()/n) if n > 1 else np.nan,
                isolated_view_fraction=float((degree == 0).mean()) if n > 1 else np.nan,
                n_view_components=int(components),
                pair_overlap_fraction_median=float(np.median(overlaps)) if overlaps else np.nan,
                pair_occluded_fraction_median=float(np.median(finite_occlusions)) if len(finite_occlusions) else np.nan,
                pair_relative_depth_error_median=float(np.median(errors)) if errors else np.nan)


def metrics_from_npz(path, settings=QCSettings()):
    # Deliberately do not load world point maps, images or feature tokens.
    from perf_analytics import provenance as artifact_files
    with np.load(artifact_files.resolve(path), allow_pickle=False) as saved:
        return reconstruction_metrics(saved['depth'], saved['depth_conf'], saved['extrinsic'], saved['intrinsic'], settings)


def compute_cached_metrics(catalogue, cache_path, settings=QCSettings(), *, progress=None):
    """Reuse QC by scene content and settings; paths/timestamps retain provenance."""
    from perf_analytics import provenance as artifact_files
    cache_path = artifact_files.resolve(cache_path)
    cached = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame()
    if not cached.empty:
        original = cached.scene_path.copy()
        cached['scene_path'] = original.map(lambda value: str(artifact_files.resolve(value)))
        if not cached.scene_path.eq(original).all():
            cached['recorded_scene_path'] = original
    if not cached.empty and cached.scene_path.duplicated().any():
        raise ValueError('Duplicate cached scene paths')
    if catalogue.scene_path.duplicated().any():
        raise ValueError('Duplicate catalogue scene paths')
    settings.validate()
    rows = []
    paths = progress(catalogue.scene_path) if progress is not None else catalogue.scene_path
    for path_string in paths:
        path = artifact_files.resolve(path_string)
        identity = artifact_files.fingerprint(path)
        fingerprint = dict(scene_path=str(path), scene_size=identity['size'], scene_sha256=identity['sha256'],
                           scene_mtime_ns=identity['mtime_ns'], settings_json=settings.cache_key())
        previous = cached.loc[cached.scene_path.eq(fingerprint['scene_path'])] if not cached.empty else cached
        same = (len(previous) and previous.iloc[0].settings_json == settings.cache_key()
                and ((pd.notna(previous.iloc[0].get('scene_sha256'))
                      and previous.iloc[0].scene_sha256 == identity['sha256'])
                     or (pd.isna(previous.iloc[0].get('scene_sha256'))
                         and previous.iloc[0].scene_size == identity['size']
                         and previous.iloc[0].scene_mtime_ns == identity['mtime_ns'])))
        if same:
            rows.append(previous.iloc[0].to_dict())
            continue
        try:
            values = metrics_from_npz(path, settings)
            rows.append({**fingerprint, **values, 'qc_error': None})
        except Exception as exc:
            rows.append({**fingerprint, 'qc_status': 'invalid_or_unreadable', 'qc_error': str(exc)})
        # Preserve cached scenes outside the current selection. Save incrementally
        # so an interrupted batch does not require recomputing finished scenes.
        refreshed = pd.DataFrame(rows)
        retained = cached.loc[~cached.scene_path.isin(refreshed.scene_path)] if not cached.empty else pd.DataFrame()
        result = pd.concat([retained, refreshed], ignore_index=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(cache_path.suffix + '.tmp')
        result.to_csv(temporary, index=False)
        temporary.replace(cache_path)
    return pd.DataFrame(rows)


def legacy_body_scale_qc(projections):
    """Extract the original MHR70 body-scale formulas and fixed QC cutoffs.

    This is a supplemental projection diagnostic, not a new exclusion policy.
    The legacy pickle is selected on manual quality, so missing rows are not passes.
    """
    keys = ['performance_id', 'img_name']
    if projections.duplicated(keys).any():
        raise ValueError('Duplicate projection image identities')
    def body_scale(keypoints):
        lengths = []
        for a, b in [(5, 6), (9, 10), (5, 9), (6, 10)]:
            distance = np.linalg.norm(np.asarray(keypoints)[a]-np.asarray(keypoints)[b])
            if np.isfinite(distance) and distance > 0:
                lengths.append(distance)
        return np.median(lengths) if lengths else np.nan
    images = projections[keys].copy()
    images['image_body_scale'] = [np.median([body_scale(pose) for pose in poses]) if len(poses) else np.nan
                                 for poses in projections.projected_3D_kps]
    rows = []
    for pid, group in images.groupby('performance_id', sort=False):
        x = group.image_body_scale.to_numpy(dtype=float)
        x = x[np.isfinite(x) & (x > 0)]
        mad = float(np.median(np.abs(np.log(x)-np.median(np.log(x))))) if len(x) >= 2 else np.nan
        ratio = float(np.quantile(x, .9)/np.quantile(x, .1)) if len(x) >= 2 else np.nan
        rows.append(dict(performance_id=pid, body_scale_n_images=len(x),
                         median_body_scale=float(np.median(x)) if len(x) else np.nan,
                         image_scale_log_mad=mad, image_scale_q90_q10=ratio,
                         legacy_body_flag_dispersion=mad > .216, legacy_body_flag_range=ratio > 2.636,
                         legacy_body_flag_qc=(mad > .216 or ratio > 2.636) if len(x) >= 2 else pd.NA))
    return images, pd.DataFrame(rows)


def _rates(y, accepted):
    good, bad = y == 1, y == 0
    return dict(n_good=int(good.sum()), n_not_good=int(bad.sum()), n_accepted=int(accepted.sum()),
                n_false_accepts=int((accepted & bad).sum()),
                good_recall=float(accepted[good].mean()) if good.any() else np.nan,
                false_accept_rate=float(accepted[bad].mean()) if bad.any() else np.nan)


def calibrate_thresholds(table, max_false_accept_rate=.05, test_size=.3, random_state=42):
    """Pick a single interpretable metric on train only; evaluate once on held-out performances.

    Original acceptance is manual score == 2, not score >= 1. Missing feature values
    abstain. No imputation of absent body-QC features or resubstitution evaluation.
    The selected rule remains a candidate, never automatically an analysis exclusion.
    """
    from sklearn.model_selection import train_test_split
    from statsmodels.stats.proportion import proportion_confint
    if not 0 <= max_false_accept_rate < 1:
        raise ValueError('Invalid maximum false-accept rate')
    labelled = table.loc[table.manual_quality_score.notna() & table.qc_status.eq('ok')].copy()
    if labelled.performance_id.duplicated().any():
        raise ValueError('Calibration requires one rated legacy scene per performance')
    y = labelled.manual_quality_score.eq(2).astype(int)
    if len(y.value_counts()) < 2 or y.value_counts().min() < 2:
        raise ValueError('Need at least two good and two non-good rated scenes with valid metrics')
    train_index, test_index = train_test_split(np.arange(len(labelled)), test_size=test_size,
                                              random_state=random_state, stratify=y)
    labelled['split'] = 'test'
    labelled.iloc[train_index, labelled.columns.get_loc('split')] = 'train'
    train, test = labelled.iloc[train_index], labelled.iloc[test_index]
    yt, yv = y.iloc[train_index].to_numpy(), y.iloc[test_index].to_numpy()
    candidates = []
    for metric, direction in FEATURE_DIRECTIONS.items():
        if metric not in train:
            continue
        values = train[metric].to_numpy(dtype=float)
        thresholds = np.unique(values[np.isfinite(values)])
        for threshold in thresholds:
            accepted = np.isfinite(values) & (values >= threshold if direction == 'higher' else values <= threshold)
            rates = _rates(yt, accepted)
            if rates['false_accept_rate'] <= max_false_accept_rate and rates['n_accepted']:
                candidates.append(dict(metric=metric, direction=direction, threshold=float(threshold), **rates))
    trials = pd.DataFrame(candidates)
    if trials.empty:
        raise ValueError('No nonempty training rule meets the requested false-accept rate; keep manual ratings')
    trials = trials.sort_values(['good_recall', 'false_accept_rate', 'metric', 'threshold'],
                                ascending=[False, True, True, True]).reset_index(drop=True)
    rule = trials.iloc[0][['metric', 'direction', 'threshold']].to_dict()
    values = test[rule['metric']].to_numpy(dtype=float)
    accepted = np.isfinite(values) & (values >= rule['threshold'] if rule['direction'] == 'higher' else values <= rule['threshold'])
    report = _rates(yv, accepted)
    if report['n_not_good']:
        low, high = proportion_confint(report['n_false_accepts'], report['n_not_good'], method='wilson')
        report.update(false_accept_wilson_low=float(low), false_accept_wilson_high=float(high))
    return rule, pd.DataFrame([report]), trials, labelled[['scene_path', 'performance_id', 'split']]


def triage_scenes(table, rule=None):
    """Preserve existing decisions, and flag new/unrated artifacts for targeted review."""
    result = table.copy()
    result['qc_recommendation'] = 'review_insufficient_evidence'
    if rule is not None:
        values = pd.to_numeric(result[rule['metric']], errors='coerce')
        passed = values.ge(rule['threshold']) if rule['direction'] == 'higher' else values.le(rule['threshold'])
        eligible = result.qc_status.eq('ok') & np.isfinite(values)
        result.loc[eligible, 'qc_recommendation'] = 'review_metric_failed'
        result.loc[eligible & passed, 'qc_recommendation'] = 'automatic_pass_candidate'
    result.loc[result.qc_status.eq('invalid_or_unreadable'), 'qc_recommendation'] = 'invalid_artifact'
    result.loc[result.manual_quality_score.eq(2), 'qc_recommendation'] = 'reuse_previous_acceptance'
    result.loc[result.manual_quality_score.isin([0, 1]), 'qc_recommendation'] = 'reuse_previous_exclusion'
    # A previously rated artifact that can no longer be read must not be accepted.
    result.loc[result.qc_status.eq('invalid_or_unreadable'), 'qc_recommendation'] = 'invalid_artifact'
    return result
