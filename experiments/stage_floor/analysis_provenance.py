"""Content fingerprints for prepared analyses and their statistical exports."""
from datetime import date, datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS_SCHEMA = 2
TABLE_IDENTITIES = {
    'images': ['performance_id', 'img_name'],
    'performance_metrics': ['performance_id', 'metric'],
    'metric_eligibility': ['performance_id', 'metric'],
    'actor_counts': ['performance_id'],
    'cohort': ['performance_id'],
    'venue_cohort_report': ['performance_id'],
}
REGENERATE_ANALYSIS = 'Regenerate the analysis with notebook 04 in a new directory.'
REGENERATE_STATISTICS = 'Regenerate statistics with notebook 06 in a new directory.'


def _canonical(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.ndarray):
        return _canonical(value.tolist())
    if isinstance(value, np.generic):
        return _canonical(value.item())
    if isinstance(value, float):
        # Hexadecimal encodes finite values exactly and handles NaN/inf explicitly.
        return {'float': value.hex()}
    if isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError('Fingerprint dictionaries require string keys')
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (date, datetime)):
        return {'datetime': value.isoformat()}
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Unsupported fingerprint value: {type(value).__name__}')


def _encoded(value):
    return json.dumps(_canonical(value), sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def table_fingerprint(frame, keys):
    """Hash values by stable row identities; preserve all nested actor-array order."""
    if (not set(keys).issubset(frame) or frame[keys].isna().any().any()
            or frame.duplicated(keys).any()):
        raise ValueError(f'Missing or duplicate fingerprint identities: {keys}')
    if not frame.columns.is_unique or not all(isinstance(c, str) for c in frame.columns):
        raise ValueError('Fingerprint tables require unique string column names')
    columns = sorted(frame.columns)
    digest = hashlib.sha256(_encoded(columns) + b'\n')
    ordered = frame.sort_values(keys)[columns]
    for row in ordered.itertuples(index=False, name=None):
        digest.update(_encoded(row) + b'\n')
    return digest.hexdigest()


def analysis_fingerprints(bundle):
    """Include decisions/exclusions, measurements, covariates and source metadata."""
    required = set(TABLE_IDENTITIES) - {'venue_cohort_report'}
    if not required.issubset(bundle):
        raise ValueError(f'Missing analysis tables: {sorted(required - set(bundle))}')
    tables = {name: table_fingerprint(bundle[name], keys)
              for name, keys in TABLE_IDENTITIES.items() if name in bundle}
    metadata = dict(bundle['metadata'])
    metadata.pop('fingerprints', None)
    # Use the same metadata representation as the JSON sidecar.
    metadata = json.loads(json.dumps(metadata, default=str))
    content = {'tables': tables, 'metadata': hashlib.sha256(_encoded(metadata)).hexdigest()}
    return {'algorithm': 'sha256-canonical-json-v1', **content,
            'analysis': hashlib.sha256(_encoded(content)).hexdigest()}


def validate_analysis(bundle, *, metadata=None):
    actual = json.loads(json.dumps(bundle['metadata'], default=str))
    if actual.get('schema_version') != ANALYSIS_SCHEMA or 'fingerprints' not in actual:
        raise ValueError(f'Analysis lacks the required content fingerprints. {REGENERATE_ANALYSIS}')
    if metadata is not None and metadata != actual:
        raise ValueError(f'Analysis metadata.json differs from analysis.pkl. {REGENERATE_ANALYSIS}')
    if actual['fingerprints'] != analysis_fingerprints(bundle):
        raise ValueError(f'Analysis content fingerprints differ. {REGENERATE_ANALYSIS}')


def validate_model_samples(samples, diagnostics, analysis):
    """Check notebook-06 complete-case samples and covariates without refitting."""
    keys = ['model_family', 'metric', 'performance_id']
    if (not set(keys).issubset(samples) or samples.empty
            or samples[keys].isna().any().any() or samples.duplicated(keys).any()):
        raise ValueError('Missing or duplicate saved model observation identities')
    if (not {'family', 'metric', 'formula'}.issubset(diagnostics)
            or diagnostics.duplicated(['family', 'metric']).any()):
        raise ValueError('Missing or duplicate saved model specifications')
    actual_groups = set(map(tuple, samples[['model_family', 'metric']].to_numpy()))
    if actual_groups != set(map(tuple, diagnostics[['family', 'metric']].to_numpy())):
        raise ValueError('Saved model samples and specifications differ')
    for (family, metric), actual in samples.groupby(['model_family', 'metric'], sort=False):
        if family not in {'period', 'year'}:
            raise ValueError(f'Unsupported saved model family: {family}')
        time = 'period' if family == 'period' else 'year'
        expected = analysis['performance_metrics'].loc[
            analysis['performance_metrics'].metric.eq(metric)].copy()
        counts = analysis['actor_counts']
        if family == 'year':
            # Preserve notebook 06's existing year-model eligibility restrictions.
            expected = expected.loc[expected.n_images >= 5]
            counts = counts.loc[counts.n_images >= 5]
        expected = expected[['performance_id', 'performance_spread', 'location', time]].copy()
        expected['performance_spread'] = pd.to_numeric(expected.performance_spread, errors='coerce')
        if family == 'year':
            expected['year'] = pd.to_numeric(expected.year, errors='coerce')
        counts = counts[['performance_id', 'n_projected_actors']].rename(
            columns={'n_projected_actors': 'performance_actor_count'}).copy()
        counts['performance_actor_count'] = pd.to_numeric(counts.performance_actor_count, errors='coerce')
        expected = expected.merge(counts, on='performance_id', how='left', validate='one_to_one')
        expected = expected.dropna(subset=['performance_spread', 'location', time, 'performance_actor_count'])
        expected['actor_count_transformed'] = np.log1p(expected.performance_actor_count)
        expected['actor_count_c'] = expected.actor_count_transformed - expected.actor_count_transformed.mean()
        if family == 'year':
            expected['year_c'] = expected.year - expected.year.mean()
        formula = f'performance_spread ~ C(location, Sum) * {"C(period, Sum)" if family == "period" else "year_c"} + actor_count_c'
        spec = diagnostics.loc[diagnostics.family.eq(family) & diagnostics.metric.eq(metric)].iloc[0]
        if spec.formula != formula or not set(expected.columns).issubset(actual):
            raise ValueError('Saved model specification or covariates differ from notebook 06')
        checked = expected.merge(actual, on='performance_id', how='outer',
                                 validate='one_to_one', indicator=True, suffixes=('_expected', ''))
        if not checked._merge.eq('both').all():
            raise ValueError('Saved model observations differ from the complete prepared sample')
        for column in expected.columns.difference(['performance_id']):
            wanted, observed = checked[column + '_expected'], checked[column]
            same = (wanted.astype(str).eq(observed.astype(str)).all()
                    if column in {'location', 'period'} else
                    np.allclose(wanted, observed, rtol=1e-12, atol=1e-12, equal_nan=False))
            if not same:
                raise ValueError(f'Saved model observations/covariates differ: {family}/{metric}/{column}')


def _file_fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_statistics(tables, analysis, directory):
    """Export new notebook-06 tables bound to a verified analysis and file contents."""
    validate_analysis(analysis)
    validate_model_samples(tables['model_samples'], tables['model_diagnostics'], analysis)
    _save_statistics_files(tables, analysis, directory)


def save_venue_type_statistics(tables, analysis, directory, *, location_types, venue_type_order,
                               notebook_path):
    """Bind venue-type results, the explicit mapping and code to the same analysis."""
    validate_analysis(analysis)
    samples = tables['venue_type_samples']
    if (not {'venue_type', 'location', 'metric'}.issubset(samples)
            or not samples.location.astype(object).map(location_types).eq(samples.venue_type).all()):
        raise ValueError('Venue-type samples differ from the declared venue classification')
    if set(venue_type_order) != set(location_types.values()) or len(set(venue_type_order)) != len(venue_type_order):
        raise ValueError('Venue-type order must contain each declared type exactly once')
    reference = samples.assign(model_family='period')
    diagnostics = pd.DataFrame([
        dict(family='period', metric=metric,
             formula='performance_spread ~ C(location, Sum) * C(period, Sum) + actor_count_c')
        for metric in samples.metric.unique()])
    validate_model_samples(reference, diagnostics, analysis)
    specification = {
        'location_types': dict(location_types), 'venue_type_order': list(venue_type_order),
        'reference_sample': 'notebook_06_location_period_complete_cases',
        'unadjusted_formula': 'performance_spread ~ C(venue_type, Sum)',
        'adjusted_formula': 'performance_spread ~ C(venue_type, Sum) * C(period, Sum) + actor_count_c',
        'ols': {'cov_type': 'HC3', 'use_t': True, 'omnibus': 'Type_III'},
        'mixed': {'groups': 'location', 're_formula': '1', 'reml': True,
                  'method': 'powell', 'maxiter': 2000, 'omnibus': 'asymptotic_Wald_chi_square'},
        'multiplicity': 'Holm_across_metrics_per_term_within_each_model_family',
        'notebook_sha256': _file_fingerprint(notebook_path),
    }
    _save_statistics_files(tables, analysis, directory, specification=specification)


def _save_statistics_files(tables, analysis, directory, *, specification=None):
    if any(not name or Path(name).name != name or '/' in name or '\\' in name for name in tables):
        raise ValueError('Statistical table names must be single path components')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(directory / f'{name}.csv', index=False)
    (directory / 'analysis_metadata.json').write_text(json.dumps(analysis['metadata'], indent=2, default=str) + '\n')
    files = [*(f'{name}.csv' for name in tables), 'analysis_metadata.json']
    if specification is not None:
        (directory / 'model_specification.json').write_text(json.dumps(specification, indent=2) + '\n')
        files.append('model_specification.json')
    manifest = {'schema_version': 1, 'analysis': analysis['metadata']['fingerprints']['analysis'],
                'files': {name: _file_fingerprint(directory / name) for name in sorted(files)}}
    # Publish the completion record only after every table has been written.
    (directory / 'statistics_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def validate_statistics(directory, analysis, required):
    directory = Path(directory)
    path = directory / 'statistics_manifest.json'
    if not path.is_file():
        raise ValueError(f'Statistics lack the required content fingerprints. {REGENERATE_STATISTICS}')
    manifest = json.loads(path.read_text())
    if (manifest.get('schema_version') != 1
            or manifest.get('analysis') != analysis['metadata']['fingerprints']['analysis']):
        raise ValueError(f'Statistics belong to a different analysis. {REGENERATE_STATISTICS}')
    files = manifest.get('files', {})
    inventory = {p.name for p in directory.glob('*.csv')} | {'analysis_metadata.json'}
    if (directory / 'model_specification.json').exists():
        inventory.add('model_specification.json')
    if (not isinstance(files, dict) or not set(required).issubset(files)
            or set(files) != inventory):
        raise ValueError(f'Statistics file inventory differs from its manifest. {REGENERATE_STATISTICS}')
    for name, digest in files.items():
        if Path(name).name != name or not (directory / name).is_file():
            raise ValueError(f'Missing or invalid statistical export: {name}. {REGENERATE_STATISTICS}')
        if digest != _file_fingerprint(directory / name):
            raise ValueError(f'Statistics content fingerprint differs: {name}. {REGENERATE_STATISTICS}')
