"""Jardin case-study calculations using saved notebook-06 statistical results.

No model fitting occurs here. Existing exports without a residual table can
reconstruct residuals from exported coefficients and the exact design rows.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from patsy import dmatrix

from experiments.stage_floor.occupation import load_analysis, bootstrap_median_ci
from experiments.stage_floor.analysis_provenance import validate_model_samples, validate_statistics

JARDIN = 'Jardin de la Vierge du lycée Saint-Joseph'
CONTES_TORDUS = 'AVIGNON_2011_65/37_AVIGNON_2011_CONTES TORDUS'
LEGACY_EXCLUDED_PHOTO = '11071801_RdL_0270.jpg'


def reconstruct_period_residuals(samples, coefficients, diagnostics):
    """Recover y-Xβ, preserving saved sum coding and centred covariates; no fit."""
    period = samples.loc[samples.model_family.eq('period')].copy()
    if period.empty or period.duplicated(['metric', 'performance_id']).any():
        raise ValueError('Need unique saved period-model observations per metric/performance')
    output = []
    for metric, data in period.groupby('metric', sort=False):
        specs = diagnostics.loc[diagnostics.family.eq('period') & diagnostics.metric.eq(metric)]
        beta = coefficients.loc[coefficients.metric.eq(metric)]
        if len(specs) != 1 or beta.empty or beta.term.duplicated().any():
            raise ValueError(f'Missing or ambiguous saved model specification: {metric}')
        rhs = specs.iloc[0].formula.split('~', 1)[1]
        design = dmatrix(rhs, data, return_type='dataframe', NA_action='raise')
        if set(design.columns) != set(beta.term) or len(design) != len(data):
            raise ValueError(f'Saved coefficient coding differs from reconstructed design: {metric}')
        values = beta.set_index('term').estimate.reindex(design.columns).to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite saved coefficients: {metric}')
        data['adjusted_residual'] = data.performance_spread.to_numpy() - design.to_numpy() @ values
        medians = data.groupby('location').adjusted_residual.transform('median')
        data['absolute_residual_deviation'] = (data.adjusted_residual - medians).abs()
        output.append(data)
    return pd.concat(output, ignore_index=True)


def load_jardin_results(analysis_dir, results_dir=None):
    """Load notebook-06 exports from the same prepared analysis; never silently refit."""
    from perf_analytics import provenance as artifact_files
    analysis_dir = artifact_files.resolve(analysis_dir)
    results_dir = artifact_files.resolve(results_dir) if results_dir is not None else analysis_dir / 'statistical_results'
    analysis = load_analysis(analysis_dir)
    required = ['analysis_metadata.json', 'model_samples.csv', 'period_coefficients.csv',
                'model_diagnostics.csv', 'dispersion_omnibus.csv', 'dispersion_contrasts.csv']
    missing = [name for name in required if not (results_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing notebook-06 exports {missing}. Set EXPORT_RESULTS=True in notebook 06 and export to a new RESULTS_DIR.')
    validate_statistics(results_dir, analysis, required)
    recorded = json.loads((results_dir / 'analysis_metadata.json').read_text())
    current = json.loads(json.dumps(analysis['metadata'], default=str))
    if recorded != current:
        raise ValueError('Notebook-07 results belong to different analysis settings or projection inputs')
    def read(name):
        return pd.read_csv(results_dir / name, float_precision='round_trip')
    samples = read('model_samples.csv')
    diagnostics = read('model_diagnostics.csv')
    validate_model_samples(samples, diagnostics, analysis)
    residuals = reconstruct_period_residuals(samples, read('period_coefficients.csv'), diagnostics)
    source = 'saved_coefficients_and_exact_model_samples_no_refit'
    if (results_dir / 'period_residuals.csv').is_file():
        saved = read('period_residuals.csv')
        keys = ['metric', 'performance_id']
        if saved.duplicated(keys).any():
            raise ValueError('Duplicate saved period residual identities')
        # Check direct residual exports against the same coefficients/samples.
        checked = residuals[keys + ['adjusted_residual', 'absolute_residual_deviation']].merge(
            saved, on=keys, how='outer', validate='one_to_one', indicator=True, suffixes=('_derived', ''))
        if not checked._merge.eq('both').all():
            raise ValueError('Saved residual table differs from saved model samples')
        for column in ['adjusted_residual', 'absolute_residual_deviation']:
            if not np.allclose(checked[column], checked[column + '_derived'], rtol=1e-10, atol=1e-12):
                raise ValueError('Saved residual values differ from saved coefficients')
        residuals = saved
        source = 'exported_period_residuals_verified_against_saved_coefficients'
    reference = analysis['performance_metrics'][['performance_id', 'metric', 'performance_spread', 'location']]
    checked = residuals.merge(reference, on=['performance_id', 'metric'], how='left',
                               validate='one_to_one', indicator=True, suffixes=('', '_prepared'))
    if (not checked._merge.eq('both').all()
            or not np.allclose(checked.performance_spread, checked.performance_spread_prepared, rtol=1e-12, atol=1e-12)
            or not checked.location.eq(checked.location_prepared).all()):
        raise ValueError('Saved model samples differ from prepared analysis observations')
    omnibus, contrasts = read('dispersion_omnibus.csv'), read('dispersion_contrasts.csv')
    if omnibus.metric.duplicated().any() or contrasts.duplicated(['metric', 'location_1', 'location_2']).any():
        raise ValueError('Duplicate saved statistical test identities')
    return dict(analysis=analysis, residuals=residuals, residual_source=source,
                dispersion_omnibus=omnibus, dispersion_contrasts=contrasts)


def jardin_contrasts(results, jardin_name=JARDIN):
    """Legacy selection: significant BF metrics, significant Holm venue contrasts."""
    metrics = results['dispersion_omnibus'].loc[results['dispersion_omnibus'].significant_adjusted, 'metric']
    posthoc = results['dispersion_contrasts']
    posthoc = posthoc.loc[posthoc.metric.isin(metrics) & posthoc.significant_adjusted
                         & (posthoc.location_1.eq(jardin_name) | posthoc.location_2.eq(jardin_name))]
    counts = results['residuals'].groupby(['metric', 'location']).size()
    rows = []
    for r in posthoc.itertuples():
        forward = r.location_1 == jardin_name
        other = r.location_2 if forward else r.location_1
        nj, no = counts.loc[(r.metric, jardin_name)], counts.loc[(r.metric, other)]
        rows.append(dict(metric=r.metric, comparison=other, n_jardin=int(nj), n_other=int(no), n_ratio=nj/no,
                         estimate_jardin_minus_other=r.estimate if forward else -r.estimate,
                         CI_low=r.CI_low if forward else -r.CI_high,
                         CI_high=r.CI_high if forward else -r.CI_low, p_adjusted=r.p_value_adjusted))
    return pd.DataFrame(rows, columns=['metric', 'comparison', 'n_jardin', 'n_other', 'n_ratio',
                                      'estimate_jardin_minus_other', 'CI_low', 'CI_high', 'p_adjusted'])


def jardin_outliers(results, jardin_name=JARDIN):
    """Legacy Tukey cutoff Q3+1.5 IQR on within-venue absolute residual deviation.

    Return all Jardin observations, flags and cutoff; never remove performances.
    Only metrics passing the original corrected Brown–Forsythe test are screened.
    """
    significant = results['dispersion_omnibus'].loc[results['dispersion_omnibus'].significant_adjusted, 'metric']
    data = results['residuals'].loc[results['residuals'].location.eq(jardin_name)
                                    & results['residuals'].metric.isin(significant)].copy()
    cutoffs = data.groupby('metric').absolute_residual_deviation.agg(
        lambda x: x.quantile(.75) + 1.5 * (x.quantile(.75) - x.quantile(.25)))
    data['outlier_threshold'] = data.metric.map(cutoffs)
    data['dispersion_outlier'] = data.absolute_residual_deviation > data.outlier_threshold
    data['direction'] = np.where(data.adjusted_residual > 0, 'high', 'low')
    summaries = results['analysis']['performance_metrics'][[
        'performance_id', 'metric', 'ci_low', 'ci_high', 'year', 'n_images', 'eligible_fraction']]
    data = data.drop(columns=[c for c in ['ci_low', 'ci_high', 'year', 'n_images', 'eligible_fraction'] if c in data])
    return data.merge(summaries, on=['performance_id', 'metric'], how='left', validate='one_to_one')


def balanced_jardin_sensitivity(df, jardin_name, other_location, n_iter=5000, random_state=42):
    """Legacy conditional subsampling of Jardin; comparison venue remains fixed.

    The interval is a subsampling range, not a two-sample confidence interval.
    """
    rng = np.random.default_rng(random_state)
    jardin = df.loc[df.location.eq(jardin_name), 'absolute_residual_deviation'].to_numpy()
    other = df.loc[df.location.eq(other_location), 'absolute_residual_deviation'].to_numpy()
    if not len(other) or len(jardin) < len(other):
        raise ValueError('Balanced subsampling requires 0 < n_other <= n_jardin')
    if n_iter < 1 or not np.isfinite(jardin).all() or not np.isfinite(other).all():
        raise ValueError('Need positive iterations and finite residual deviations')
    estimates = np.asarray([rng.choice(jardin, size=len(other), replace=False).mean() - other.mean()
                            for _ in range(n_iter)])
    return dict(other_location=other_location, n_each=len(other), mean_estimate=estimates.mean(),
                ci_low=np.percentile(estimates, 2.5), ci_high=np.percentile(estimates, 97.5),
                fraction_positive=np.mean(estimates > 0))


def photo_sensitivity(images, performance_id=CONTES_TORDUS, metric='median_mst_spread_norm',
                      excluded_photo=LEGACY_EXCLUDED_PHOTO, n_boot=10000, random_state=42):
    """Report baseline and the explicitly named legacy photo exclusion separately."""
    subset = images.loc[images.performance_id.eq(performance_id)]
    if subset.empty or subset.duplicated(['performance_id', 'img_name']).any():
        raise ValueError('Need unique photographs for the exact case-study performance')
    rows = []
    variants = [('all_photos', subset)]
    if subset.img_name.eq(excluded_photo).any():
        variants.append(('legacy_one_photo_exclusion', subset.loc[~subset.img_name.eq(excluded_photo)]))
    for label, selected in variants:
        values = selected[metric].dropna()
        low, high = bootstrap_median_ci(values, n_boot=n_boot, ci=95, random_state=random_state)
        rows.append(dict(variant=label, n_photos_total=len(selected), n_photos_eligible=len(values),
                         median=values.median(), ci_low=low, ci_high=high))
    return pd.DataFrame(rows)
