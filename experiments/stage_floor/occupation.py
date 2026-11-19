"""Preparation for occupation analysis, independent of pose extraction backends.

Legacy scientific choices are explicit. Raw per-actor arrays remain aligned;
only the separate analysis_actor_positions field removes invalid anchors.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from perf_analytics import provenance as artifact_files

from perf_analytics.floor_detection.spatial_metrics import (
    compute_spatial_metrics, compute_occupied_center_reference,
    center_periphery_metrics, orientation_polarisation,
)
from experiments.stage_floor.qc import legacy_body_scale_qc
from experiments.stage_floor.analysis_provenance import (
    ANALYSIS_SCHEMA, REGENERATE_ANALYSIS, analysis_fingerprints, validate_analysis,
)

KEYS = ['performance_id', 'img_name']
KNOWN_EXCLUSIONS = (
    'AVIGNON_2010_64/38.3_AVIGNON_2010_BLACK_MONODIE_TIFF',
    'AVIGNON_2012_66/40_AVIGNON_2012_LA FILLE',
    'AVIGNON_2013_67/56_AVIGNON_2013_GARDEN PARTY',
    'AVIGNON_2017_71/AVIGNON_2017_08_LA MEME CHOSE',
)
NORMALISED_COLUMNS = (
    'median_spread', 'median_centroid_spread', 'median_mst_spread',
    'pca_major_spread', 'pca_minor_spread', 'vertical_span', 'vertical_spread',
    'median_distance_to_reference_center',
)
METRICS = (
    'median_spread_norm', 'median_mst_spread_norm', 'median_centroid_spread_norm',
    'vertical_span_norm', 'polarisation', 'relative_peripherality',
)


@dataclass(frozen=True)
class AnalysisSettings:
    min_performance_images: int = 10
    min_metric_images: int = 5
    apply_body_scale_exclusions: bool = True
    known_exclusions: tuple = KNOWN_EXCLUSIONS
    n_boot: int = 1000
    ci: float = 95
    random_state: int = 42

    def validate(self):
        for name in ['min_performance_images', 'min_metric_images', 'n_boot']:
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not 0 < self.ci < 100:
            raise ValueError('ci must be between 0 and 100')
        return self


def validate_image_keys(frame):
    if not set(KEYS).issubset(frame):
        raise ValueError('Image tables require performance_id and img_name; bare filenames are insufficient')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate compound image identities')


def load_projection_inputs(paths):
    """Read explicitly selected trusted pickles; reject repeated reconstruction runs.

    A performance may appear in only one input artifact. No QC label or preferred
    source is inferred from the filename. Select accepted runs before preparation.
    """
    rows, provenance, seen = [], [], set()
    for value in paths:
        path = artifact_files.resolve(value)
        frame = pd.read_pickle(path)
        validate_image_keys(frame)
        overlap = seen.intersection(frame.performance_id)
        if overlap:
            raise ValueError(f'Multiple projection inputs for performances: {sorted(overlap)}')
        seen.update(frame.performance_id)
        metadata = frame.attrs.get('stage_space')
        provenance.append(dict(projection_path=str(path), size=path.stat().st_size,
                               mtime_ns=path.stat().st_mtime_ns, stage_space=metadata,
                               fingerprint=artifact_files.fingerprint(path),
                               provenance_status='recorded' if metadata else 'legacy_unrecorded'))
        if metadata and metadata.get('scene_fingerprint'):
            provenance[-1]['scene_fingerprint'] = metadata['scene_fingerprint']
        frame = frame.copy()
        frame.attrs = {}
        frame['projection_path'] = str(path)
        rows.append(frame)
    if not rows:
        raise ValueError('Select at least one projection artifact')
    result = pd.concat(rows, ignore_index=True)
    validate_image_keys(result)
    return result, provenance


def prepare_occupation(images, settings=AnalysisSettings(), *, decisions=None, provenance=None):
    """Preserve the legacy cohort, metrics and normalisation without mutating inputs.

    Optional decisions need projection_path, performance_id, decision. Missing or
    review decisions exclude; accept/exclude are authoritative for that artifact.
    Without decisions the input is explicitly treated as an already selected cohort,
    as with the historical manually accepted projection pickle. No automatic
    reconstruction-QC candidate is promoted to an accepted analytical observation.
    """
    settings.validate()
    validate_image_keys(images)
    required = {'projected_actor_positions', 'projected_3D_kps', 'projected_forward_dirs', 'location', 'period'}
    if not required.issubset(images):
        raise ValueError(f'Missing projection columns: {sorted(required.difference(images))}')
    frame = images.copy().reset_index(drop=True)
    frame.attrs = {}
    if frame.empty:
        raise ValueError('No projection images')
    if 'projection_path' not in frame:
        frame['projection_path'] = 'in_memory'
    if (frame.groupby('performance_id').projection_path.nunique() != 1).any():
        raise ValueError('Select one projection artifact per performance')
    for column in ['location', 'period']:
        if (frame.groupby('performance_id')[column].nunique(dropna=False) != 1).any():
            raise ValueError(f'Conflicting performance metadata: {column}')
    # Preserve historical identifier-derived years; do not introduce a new cohort join.
    frame['year'] = frame.performance_id.map(lambda p: int(str(p).split('_')[1]))
    masks = []
    for row in frame.itertuples():
        n = len(row.projected_actor_positions)
        for column in ['projected_3D_kps', 'projected_forward_dirs', 'detection_ids',
                       'pose_scales', 'pose_scale_origin', 'projection_status']:
            if column in frame and len(getattr(row, column)) != n:
                raise ValueError(f'Unaligned actors in {row.performance_id}/{row.img_name}: {column}')
        masks.append([p is not None and np.asarray(p).shape == (3,) and np.isfinite(p).all()
                      for p in row.projected_actor_positions])
    frame['actor_anchor_valid'] = masks
    frame['analysis_actor_positions'] = [[list(p) for p, valid in zip(ps, mask) if valid]
                                         for ps, mask in zip(frame.projected_actor_positions, masks)]
    frame['n_projected_actors'] = frame.analysis_actor_positions.map(len)
    ledger = frame.groupby('performance_id', sort=True).agg(
        projection_path=('projection_path', 'first'), location=('location', 'first'),
        period=('period', 'first'), year=('year', 'first'), n_images_total=('img_name', 'nunique'),
    ).reset_index()
    ledger['known_exclusion'] = ledger.performance_id.isin(settings.known_exclusions)
    ledger['insufficient_images'] = ledger.n_images_total < settings.min_performance_images
    ledger['reconstruction_decision'] = 'input_cohort_already_selected'
    if decisions is not None:
        keys = ['projection_path', 'performance_id']
        if not set(keys + ['decision']).issubset(decisions):
            raise ValueError('QC decisions require projection_path, performance_id, decision')
        if decisions[keys].isna().any().any() or decisions.duplicated(keys).any():
            raise ValueError('Missing/duplicate artifact-specific QC decision identities')
        if not decisions.decision.isin(['accept', 'exclude', 'review']).all():
            raise ValueError('QC decision must be accept, exclude or review')
        ledger = ledger.drop(columns='reconstruction_decision').merge(
            decisions[keys + ['decision']].rename(columns={'decision': 'reconstruction_decision'}),
            on=keys, how='left', validate='one_to_one',
        )
        ledger['reconstruction_decision'] = ledger.reconstruction_decision.fillna('missing_review')
    ledger['reconstruction_excluded'] = ~ledger.reconstruction_decision.isin(['accept', 'input_cohort_already_selected'])
    initial = ~(ledger.known_exclusion | ledger.insufficient_images | ledger.reconstruction_excluded)
    work = frame.loc[frame.performance_id.isin(ledger.loc[initial, 'performance_id'])].copy().reset_index(drop=True)
    if work.empty:
        raise ValueError('No performances remain after initial cohort selection')
    # Source arrays stay aligned. Legacy body-scale medians deliberately include
    # every source skeleton (including NaN actors), matching np.median, not nanmedian.
    body_images, body_qc = legacy_body_scale_qc(work)
    work['body_scale'] = body_images.image_body_scale.to_numpy()
    metrics = work.analysis_actor_positions.apply(compute_spatial_metrics).apply(pd.Series)
    work = work.join(metrics)
    work['polarisation'] = work.projected_forward_dirs.apply(orientation_polarisation)
    references = {}
    for pid, group in work.groupby('performance_id'):
        references[pid] = compute_occupied_center_reference([p for p in group.analysis_actor_positions if len(p)])
    work['estimated_centre'] = work.performance_id.map(lambda p: references[p]['center'])
    work['estimated_radius'] = work.performance_id.map(lambda p: references[p]['radius'])
    centre_metrics = work.apply(lambda r: center_periphery_metrics(
        r.analysis_actor_positions, r.estimated_centre, r.estimated_radius), axis=1, result_type='expand')
    work = pd.concat([work, centre_metrics], axis=1)
    for column in NORMALISED_COLUMNS:
        work[f'{column}_norm'] = work[column] / work.body_scale
    ledger = ledger.merge(body_qc, on='performance_id', how='left', validate='one_to_one')
    ledger['body_scale_excluded'] = ledger.legacy_body_flag_qc.fillna(False).astype(bool) & settings.apply_body_scale_exclusions
    ledger['included'] = initial.to_numpy() & ~ledger.body_scale_excluded
    ledger['exclusion_reasons'] = ledger.apply(lambda r: ';'.join(name for name in [
        'known_exclusion', 'insufficient_images', 'reconstruction_excluded', 'body_scale_excluded'] if r[name]), axis=1)
    work = work.loc[work.performance_id.isin(ledger.loc[ledger.included, 'performance_id'])].copy().reset_index(drop=True)
    if work.empty:
        raise ValueError('No performances remain after body-scale QC')
    tables, eligibility = [], []
    for metric in METRICS:
        summary = compute_spread_performance(work, metric, n_boot=settings.n_boot, ci=settings.ci,
                                             random_state=settings.random_state)
        summary['metric'] = metric
        summary['eligible'] = summary.n_images >= settings.min_metric_images
        eligibility.append(summary)
        tables.append(summary.loc[summary.eligible].copy())
    performance_metrics = pd.concat(tables, ignore_index=True)
    metric_eligibility = pd.concat(eligibility, ignore_index=True)
    actor_counts = compute_spread_performance(work, 'n_projected_actors', n_boot=settings.n_boot,
                                              ci=settings.ci, random_state=settings.random_state)
    actor_counts = actor_counts.rename(columns={'performance_spread': 'n_projected_actors'})
    return dict(images=work, performance_metrics=performance_metrics, metric_eligibility=metric_eligibility,
                actor_counts=actor_counts, cohort=ledger,
                metadata=dict(schema_version=ANALYSIS_SCHEMA, settings=asdict(settings), metrics=list(METRICS),
                              projection_inputs=provenance or [],
                              coordinate_system='VGGT_world_XZ_assumed_horizontal_Y_vertical_unaligned',
                              normalisation='legacy_per_image_median_MHR70_torso_size',
                              body_qc_cutoffs=dict(log_mad=.216, q90_q10=2.636),
                              source_actor_arrays='unaltered; analysis_actor_positions masks finite anchors',
                              reconstruction_selection='artifact_specific_decisions' if decisions is not None else 'input_cohort_already_selected'))


def save_analysis(bundle, directory):
    """Publish a new analysis, updating its metadata with content fingerprints."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    if bundle['metadata'].get('schema_version') != ANALYSIS_SCHEMA:
        raise ValueError(REGENERATE_ANALYSIS)
    bundle['metadata'] = {**bundle['metadata'], 'fingerprints': analysis_fingerprints(bundle)}
    directory.mkdir(parents=True, exist_ok=False)
    pd.to_pickle(bundle, directory / 'analysis.pkl')
    for name in ['performance_metrics', 'metric_eligibility', 'actor_counts', 'cohort']:
        bundle[name].to_csv(directory / f'{name}.csv', index=False)
    # Presence of metadata marks a completed export; source provenance is retained.
    (directory / 'metadata.json').write_text(json.dumps(bundle['metadata'], indent=2, default=str) + '\n')


def load_analysis(directory):
    directory = artifact_files.resolve(directory)
    metadata = json.loads(artifact_files.resolve(directory / 'metadata.json').read_text())
    if metadata.get('schema_version') != ANALYSIS_SCHEMA:
        raise ValueError(f'Unsupported occupation-analysis schema. {REGENERATE_ANALYSIS}')
    bundle = pd.read_pickle(artifact_files.resolve(directory / 'analysis.pkl'))  # trusted local artifact
    validate_image_keys(bundle['images'])
    if bundle['performance_metrics'].duplicated(['performance_id', 'metric']).any():
        raise ValueError('Duplicate performance-metric observations')
    validate_analysis(bundle, metadata=metadata)
    return bundle
def bootstrap_median_ci(x, n_boot=1000, ci=95, random_state=42):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)

    if len(x) == 0:
        return np.nan, np.nan

    if len(x) == 1:
        return x[0], x[0]

    rng = np.random.default_rng(random_state)

    boot_medians = [
        np.median(rng.choice(x, size=len(x), replace=True))
        for _ in range(n_boot)
    ]

    alpha = (100 - ci) / 2
    low, high = np.percentile(boot_medians, [alpha, 100 - alpha])

    return low, high

def compute_spread_performance(
    images,
    spread_col,
    n_boot=1000,
    ci=95,
    min_eligible_images=None,
    min_eligible_fraction=None,
    random_state=42,
):
    """
    Reduce image-level measurements to one median value per performance.

    For metrics that are undefined for some images (e.g. ensemble metrics
    when only one performer is detected), retain the performance only if
    sufficient eligible images are available.
    """
    rows = []

    for performance_id, g in images.groupby("performance_id"):
        
        n_images_total = len(g)

        x = g[spread_col].dropna()
        n_images_eligible = len(x)

        eligible_fraction = (
            n_images_eligible / n_images_total
            if n_images_total > 0 else np.nan
        )

        if (
            min_eligible_images is not None 
            and n_images_eligible < min_eligible_images
        ):
            continue

        if (
            min_eligible_fraction is not None
            and eligible_fraction < min_eligible_fraction
        ):
            continue

        median = x.median()
        ci_low, ci_high = bootstrap_median_ci(
            x,
            n_boot=n_boot,
            ci=ci,
            random_state=random_state,
        )

        rows.append({
            "performance_id": performance_id,
            "performance_spread": median,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "err_low": median - ci_low,
            "err_high": ci_high - median,
            "spread_mean": x.mean(),
            "spread_std": x.std(),
            "spread_iqr": x.quantile(0.75) - x.quantile(0.25),
            "n_images": n_images_eligible,
            "n_images_total": n_images_total,
            "eligible_fraction": eligible_fraction,
            "location": g["location"].iloc[0],
            "year": g["year"].iloc[0],
            "period": g["period"].iloc[0],
        })

    return pd.DataFrame(rows)
