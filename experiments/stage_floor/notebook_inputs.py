"""Read the explicit notebook-02 handoff without treating completeness as QC."""
from pathlib import Path

import numpy as np
import pandas as pd
from experiments.stage_floor.notebook_config import saved_pose_source_name
from perf_analytics.config.corpus import IMAGE_ID_COLUMNS, validate_image_records
from perf_analytics import provenance as artifact_files

KEYS = list(IMAGE_ID_COLUMNS)


def attach_performance_metadata(images, performances, *, location_corrections=None):
    """Fill location/period by performance without changing compound image order.

    Nonmissing disagreements fail except for explicit reviewed location rules
    whose old label and workbook destination both match exactly. Original
    artifacts/provenance remain unchanged; applied rules enter the join report.
    Missing labels remain missing when neither
    source supplies them, preserving downstream missing-venue/period policies.
    Actor arrays, image identifiers and all other columns are left untouched.
    """
    result = validate_image_records(images)
    fields = ['location', 'period']
    if not {'performance_id', *fields}.issubset(performances):
        raise ValueError('Performance metadata requires performance_id, location and period')
    reference = performances[['performance_id', *fields]].copy()
    if (reference.performance_id.map(lambda value: not isinstance(value, str) or not value.strip()).any()
            or reference.performance_id.duplicated().any()):
        raise ValueError('Performance metadata requires unique nonmissing performance_id values')
    joined = result[KEYS].merge(reference, on='performance_id', how='left', sort=False,
                                validate='many_to_one', indicator=True)
    if not joined['_merge'].eq('both').all():
        missing = joined.loc[joined['_merge'].ne('both'), 'performance_id'].unique().tolist()
        raise ValueError(f'Projection performances missing from performance metadata: {missing}')
    if list(joined[KEYS].itertuples(index=False, name=None)) != list(result[KEYS].itertuples(index=False, name=None)):
        raise ValueError('Performance metadata join changed compound image identities or order')
    report = dict(join_on=['performance_id'], image_identity=KEYS.copy(), fields=fields,
                  n_images=len(result), n_performances=result.performance_id.nunique(),
                  filled_images={}, unresolved_images={})
    corrections = {} if location_corrections is None else location_corrections
    if not isinstance(corrections, dict):
        raise ValueError('Reviewed location corrections require a mapping by performance_id')
    report['reviewed_location_corrections'] = dict(configured=corrections, applied=[])
    for pid, rule in corrections.items():
        if (not isinstance(pid, str) or not pid.strip() or not isinstance(rule, dict)
                or not {'from', 'to', 'reason'}.issubset(rule)
                or set(rule) - {'from', 'to', 'reason', 'reviewed_on'}
                or any(not isinstance(value, str) or not value.strip() for value in rule.values())
                or rule['from'] == rule['to']):
            raise ValueError('Reviewed location corrections need explicit old/new labels and a reason')
        selected = result.performance_id.eq(pid)
        if not selected.any():
            continue
        if ('location' not in result or not result.loc[selected, 'location'].eq(rule['from']).fillna(False).all()
                or not joined.loc[selected.to_numpy(), 'location'].eq(rule['to']).fillna(False).all()):
            raise ValueError(f'Reviewed location correction differs from saved/workbook labels: {pid}')
        if ('projection_path' not in result or result.loc[selected, 'projection_path'].isna().any()
                or result.loc[selected, 'projection_path'].nunique() != 1):
            raise ValueError('Reviewed location correction requires one recorded projection per performance')
        if isinstance(result.location.dtype, pd.CategoricalDtype) and rule['to'] not in result.location.cat.categories:
            result['location'] = result.location.cat.add_categories([rule['to']])
        result.loc[selected, 'location'] = rule['to']
        report['reviewed_location_corrections']['applied'].append(dict(
            performance_id=pid, projection_path=result.loc[selected, 'projection_path'].iloc[0],
            n_images=int(selected.sum()), **rule))

    def missing_values(values):
        return values.isna() | values.map(lambda value: isinstance(value, str) and not value.strip())

    for column in fields:
        incoming = joined[column].set_axis(result.index)
        incoming_missing = missing_values(incoming)
        incoming = incoming.mask(incoming_missing)
        if column not in result:
            result[column] = incoming
            filled = ~incoming_missing
        else:
            original = result[column]
            original_missing = missing_values(original)
            conflicts = (~original_missing & ~incoming_missing
                         & ~original.astype(object).eq(incoming.astype(object)).fillna(False))
            if conflicts.any():
                identities = result.loc[conflicts, KEYS].to_dict('records')
                raise ValueError(f'Conflicting performance metadata for {column}: {identities[:10]}')
            filled = original_missing & ~incoming_missing
            if original_missing.any():
                # Retain an existing categorical ordering when adding labels.
                if isinstance(original.dtype, pd.CategoricalDtype):
                    extra = incoming.loc[filled & ~incoming.isin(original.cat.categories)].unique()
                    original = original.cat.add_categories(extra)
                result[column] = original.where(~original_missing, incoming.astype(object))
        if (result.groupby('performance_id')[column].nunique(dropna=False) > 1).any():
            raise ValueError(f'Conflicting projection metadata within a performance: {column}')
        report['filled_images'][column] = int(filled.sum())
        report['unresolved_images'][column] = int(missing_values(result[column]).sum())
    return result, report


def complete_projection_inputs(batch_directory, source=None):
    """Read completed publication poses; explicit names support recorded handoffs."""
    if source is None:
        source = saved_pose_source_name(batch_directory)
    path = artifact_files.resolve(batch_directory) / f'complete_projection_inputs_{source}.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Run notebook 02 first: {path}')
    frame = pd.read_csv(path)
    required = {'source', 'performance_id', 'projection_path', 'scene_path',
                'processing_complete', 'job_status'}
    if not required.issubset(frame):
        raise ValueError(f'Incomplete projection handoff columns: {sorted(required - set(frame))}')
    if frame.empty:
        raise ValueError(f'No completed {source} projections in {path}')
    if (frame[['performance_id', 'projection_path', 'scene_path']].isna().any().any()
            or frame.performance_id.duplicated().any() or frame.projection_path.duplicated().any()):
        raise ValueError('Missing or duplicate projection handoff identities/paths')
    if (not frame.source.eq(source).all()
            or not frame.processing_complete.eq(True).all()
            or not frame.job_status.isin(['projected', 'reused']).all()):
        raise ValueError('Projection handoff has inconsistent source identities or incomplete/failed jobs')
    for column in ['projection_path', 'scene_path']:
        original = frame[column].copy()
        frame[column] = original.map(lambda value: str(artifact_files.resolve(value)))
        if not frame[column].eq(original).all():
            frame[f'recorded_{column}'] = original
    if frame.projection_path.duplicated().any():
        raise ValueError('Duplicate resolved projection paths')
    return frame


def reviewed_reconstruction_decisions(inputs, catalogue):
    """Reuse historical reviews only for the exact scene in each projection job.

    New embedded-manifest scenes stay in review even when their performance has
    an old good rating. A new pose extraction does not invalidate a scene review.
    """
    keys = ['performance_id', 'scene_path']
    if catalogue.duplicated(keys).any():
        raise ValueError('Duplicate scene catalogue identities')
    joined = inputs.merge(catalogue[keys + ['manual_quality_score', 'catalogue_status', 'legacy_label_eligible']],
                          on=keys, how='left', validate='one_to_one')
    reviewed = (joined.catalogue_status.eq('ok') & joined.legacy_label_eligible.eq(True)
                & joined.manual_quality_score.notna())
    joined['decision'] = np.where(reviewed, np.where(joined.manual_quality_score.eq(2), 'accept', 'exclude'), 'review')
    return joined[['projection_path', 'performance_id', 'scene_path', 'decision', 'manual_quality_score']]


def validate_projection_provenance(provenance, inputs, *, source_kind, source_version, images=None):
    """Validate saved provenance and, when supplied, exact ordered image pairs."""
    if inputs.projection_path.isna().any() or inputs.projection_path.duplicated().any():
        raise ValueError('Projection handoff requires unique nonmissing artifact paths')
    expected = inputs.set_index('projection_path')
    paths = [item['projection_path'] for item in provenance]
    if len(paths) != len(set(paths)) or set(paths) != set(expected.index):
        raise ValueError('Projection provenance artifacts differ from the handoff')
    if images is not None:
        validate_image_records(images)
        if 'projection_path' not in images or set(images.projection_path) != set(expected.index):
            raise ValueError('Projection image artifacts differ from the handoff')
    for item in provenance:
        path = item['projection_path']
        meta = item.get('stage_space') or {}
        pose = meta.get('pose_source', {})
        if (pose.get('source_kind') != source_kind or pose.get('source_version') != source_version
                or meta.get('projection', {}).get('rotation_extrinsic_convention') != 'w2c'):
            raise ValueError(f'Projection source/version/w2c provenance differs: {path}')
        scene = meta.get('scene_path')
        if not scene or str(artifact_files.resolve(scene, expected=item.get('scene_fingerprint'))) != expected.loc[path, 'scene_path']:
            raise ValueError(f'Projection scene differs from batch handoff: {path}')
        manifest_images = validate_image_records(pd.DataFrame(meta.get('manifest', {}).get('images', [])))
        if set(manifest_images.performance_id) != {expected.loc[path, 'performance_id']}:
            raise ValueError(f'Projection performance differs from batch handoff: {path}')
        if images is not None:
            actual = images.loc[images.projection_path.eq(path), KEYS]
            if list(actual.itertuples(index=False, name=None)) != list(manifest_images[KEYS].itertuples(index=False, name=None)):
                raise ValueError(f'Projection compound image identities/order differ from the manifest: {path}')
