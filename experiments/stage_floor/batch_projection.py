"""CPU batch projection and corpus-specific coverage/imputation reports.

Scenes and ordered inputs are frozen before execution. Pose data are read per
performance. Existing outputs are reused only for unchanged inputs; an evolving
pose dataset requires a new batch snapshot once a projected job becomes stale.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from perf_analytics.config.corpus import validate_image_records
from perf_analytics import provenance as artifact_files
from perf_analytics.poses.artifacts import image_result_path
from perf_analytics.poses.sources import PoseDatasetSourceReader
from perf_analytics.stage_space.artifacts import MANIFEST_KEY, ReconstructionManifest, load_manifest, validate_scene
from experiments.stage_floor.selection import make_manifest
from experiments.stage_floor.workflow import project_source, POLICIES

KEYS = ['performance_id', 'img_name']
COUNTS = ['n_input_poses', 'n_successful_poses', 'n_failed_poses', 'n_selected_poses',
          'n_valid_positions', 'n_projected_poses', 'n_estimated_scales', 'n_imputed_image',
          'n_imputed_performance', 'n_missing_scales']
INCOMPLETE = {'unprocessed', 'outside_dataset', 'legacy_unknown'}


def _json(value):
    return json.dumps(value, sort_keys=True, default=str)


def fingerprint(path):
    return artifact_files.fingerprint(artifact_files.resolve(path))


def _component(value):
    if not isinstance(value, str) or not value or value in {'.', '..'} or any(c in value for c in '/\\'):
        raise ValueError('Run/source names must be nonempty single path components')
    return value


def load_projection_source(spec, manifest):
    """Read the supplied pose dataset for a convention check; no inference."""
    if spec['kind'] == 'pose_dataset':
        return PoseDatasetSourceReader(artifact_files.resolve(spec['stage_directory'])).load(records=manifest.images)
    raise ValueError('Unsupported pose source kind')


def build_projection_plan(performances, scenes_directory, *, scene_run_tag=None, scene_overrides=None,
                          legacy_orders=None, image_metadata=None, legacy_manifest_paths=None):
    """Plan one exact scene per performance. No pose-dependent sampling or QC filtering.

    None run tag selects historical unsuffixed scenes; otherwise use notebook-01
    filenames. Overrides and explicit historical manifests are keyed by performance.
    Legacy order comes from saved projection rows, never a fresh pose sample.
    """
    if performances.performance_id.isna().any() or performances.performance_id.duplicated().any():
        raise ValueError('Performance metadata requires unique nonmissing identities')
    if scene_run_tag is not None:
        _component(scene_run_tag)
    if legacy_orders is not None:
        validate_image_records(legacy_orders)
    if image_metadata is not None:
        validate_image_records(image_metadata)
    overrides, explicit = scene_overrides or {}, legacy_manifest_paths or {}
    if set(overrides).difference(performances.performance_id) or set(explicit).difference(performances.performance_id):
        raise ValueError('Scene/manifest overrides reference performances outside the requested list')
    manifests, rows = {}, []
    paths = set()
    for pid in performances.performance_id:
        suffix = f'_{scene_run_tag}' if scene_run_tag is not None else ''
        path = artifact_files.resolve(overrides.get(pid, Path(scenes_directory) / f"vggt_{pid.replace('/', '_')}{suffix}.npz"))
        if path in paths:
            raise ValueError('Two performances resolve to the same scene filename')
        paths.add(path)
        row = dict(performance_id=pid, scene_path=str(path), n_images=np.nan,
                   plan_status='missing_scene', plan_error=None, scene_fingerprint=_json(fingerprint(path)))
        try:
            if not path.is_file():
                rows.append(row)
                continue
            with np.load(path, allow_pickle=False) as saved:
                embedded = MANIFEST_KEY in saved.files
                if embedded:
                    manifest = ReconstructionManifest.from_json(str(saved[MANIFEST_KEY].item()))
                elif pid in explicit:
                    manifest = load_manifest(artifact_files.resolve(explicit[pid]))
                else:
                    ordered = legacy_orders.loc[legacy_orders.performance_id.eq(pid)] if legacy_orders is not None else pd.DataFrame()
                    if ordered.empty or image_metadata is None:
                        row['plan_status'] = 'missing_legacy_order'
                        rows.append(row)
                        continue
                    dimensions = image_metadata.loc[image_metadata.performance_id.eq(pid), KEYS + ['img_width', 'img_height']]
                    columns = KEYS + [c for c in ['location', 'period', 'year'] if c in ordered]
                    records = ordered[columns].merge(dimensions, on=KEYS, how='left', sort=False, validate='one_to_one')
                    if records[KEYS].to_dict('records') != ordered[KEYS].to_dict('records'):
                        raise ValueError('Metadata join changed historical reconstruction order')
                    manifest = make_manifest(records, reconstruction_id=f'legacy:{pid}', max_images=None)
                    manifest.metadata['selection'] = {'ordering': 'saved_projection_row_order', 'resampled': False}
                if not manifest.images.performance_id.eq(pid).all():
                    raise ValueError('Scene/manifest belongs to a different performance')
                if len(saved['extrinsic']) != len(manifest.images):
                    raise ValueError('Scene/manifest frame counts differ')
            manifests[pid] = manifest
            row.update(n_images=len(manifest.images), plan_status='ready',
                       correspondence='embedded_manifest' if embedded else 'caller_supplied_legacy_order_unverifiable')
        except Exception as exc:
            row.update(plan_status='scene_error', plan_error=f'{type(exc).__name__}: {exc}')
        rows.append(row)
    return pd.DataFrame(rows), manifests


def projection_coverage(projected, *, source_name):
    """Image rows distinguish missing extraction, successful empties and filtering."""
    rows = []
    for i, row in projected.iterrows():
        outcomes = row.pose_outcomes
        origins = row.pose_scale_origin
        rows.append(dict(performance_id=row.performance_id, img_name=row.img_name, frame_index=i,
            source=source_name, source_kind=row.source_kind, source_version=row.source_version,
            pose_image_status=row.pose_image_status,
            n_input_poses=len(outcomes), n_successful_poses=sum(p['pose_status'] == 'ok' for p in outcomes),
            n_failed_poses=sum(p['pose_status'] == 'error' for p in outcomes), n_selected_poses=len(row.detection_ids),
            n_valid_positions=sum(np.asarray(p).shape == (3,) and np.isfinite(p).all() for p in row.projected_actor_positions),
            n_projected_poses=sum(s == 'ok' for s in row.projection_status),
            n_estimated_scales=sum(s == 'estimated' for s in origins),
            n_imputed_image=sum(s == 'image_median' for s in origins),
            n_imputed_performance=sum(s == 'performance_median' for s in origins),
            n_missing_scales=sum(s == 'missing' for s in origins)))
    result = pd.DataFrame(rows)
    if result.duplicated(['source'] + KEYS).any():
        raise ValueError('Duplicate coverage image identities')
    return result


def corpus_report(jobs, images):
    """Weighted counts/rates per corpus; never pool different extraction policies."""
    rows = []
    for name, group in jobs.groupby('source', sort=False):
        covered = images.loc[images.source.eq(name)] if not images.empty else images
        observed = covered.loc[covered.coverage_status.eq('observed')] if not covered.empty else covered
        ok = group.loc[group.job_status.isin(['projected', 'projected_pending', 'reused', 'reused_pending'])]
        selected = int(observed.n_selected_poses.sum()) if not observed.empty else 0
        imputed_image = int(observed.n_imputed_image.sum()) if not observed.empty else 0
        imputed_perf = int(observed.n_imputed_performance.sum()) if not observed.empty else 0
        missing = int(observed.n_missing_scales.sum()) if not observed.empty else 0
        total_imputed = imputed_image + imputed_perf
        rows.append(dict(source=name, n_jobs=len(group), n_completed_jobs=len(ok),
            n_failed_or_blocked_jobs=len(group)-len(ok), n_images_with_known_order=len(covered),
            n_images_observed=len(observed),
            n_images_unprocessed=int(observed.pose_image_status.eq('unprocessed').sum()) if not observed.empty else 0,
            n_images_outside_dataset=int(observed.pose_image_status.eq('outside_dataset').sum()) if not observed.empty else 0,
            n_images_legacy_unknown=int(observed.pose_image_status.eq('legacy_unknown').sum()) if not observed.empty else 0,
            n_selected_poses=selected, n_imputed_image=imputed_image, n_imputed_performance=imputed_perf,
            n_missing_scales=missing, n_projected_poses=int(observed.n_projected_poses.sum()) if not observed.empty else 0,
            imputation_rate=total_imputed/selected if selected else np.nan,
            missing_scale_rate=missing/selected if selected else np.nan,
            n_performances_with_imputation=int((ok.n_imputed_total > 0).sum()) if not ok.empty else 0,
            n_performances_with_performance_imputation=int((ok.n_imputed_performance > 0).sum()) if not ok.empty else 0))
    return pd.DataFrame(rows)


def _atomic_pickle(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.pkl', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        frame.to_pickle(temporary)
        os.link(temporary, path)  # publish complete file; fail if already present
    finally:
        temporary.unlink(missing_ok=True)


def _csv(frame, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def run_projection_batch(plan, manifests, sources, output_directory, *, progress=None):
    """Run/resume an immutable batch snapshot, with bounded per-performance memory.

    New pose files are checked before/after projection and when resuming. Changed
    completed inputs are reported stale, never overwritten or silently reused.
    Failures are isolated per scene/source; reports are checkpointed after each job.
    """
    if plan.empty or not sources:
        raise ValueError('Need a nonempty scene plan and pose-source list')
    if plan.performance_id.duplicated().any():
        raise ValueError('Select one scene per performance')
    if len(sources) != 1 or sources[0]['kind'] != 'pose_dataset' or sources[0]['policy'] != 'on_stage':
        raise ValueError('Publication batches require exactly one on-stage pose dataset')
    names = [_component(sources[0]['name'])]
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    specification = dict(schema_version=1, sources=sources, convention='w2c',
        plan=plan[['performance_id', 'scene_path', 'scene_fingerprint']].to_dict('records'),
        manifests={pid: m.to_json() for pid,m in manifests.items()})
    spec_path = directory / 'batch_spec.json'
    if spec_path.exists():
        if not artifact_files.equivalent(json.loads(spec_path.read_text()), specification):
            raise ValueError('Batch configuration changed; choose a new output directory')
    else:
        with spec_path.open('x') as stream:
            stream.write(_json(specification) + '\n')
    readers, roots, source_errors = {}, {}, {}
    for spec in sources:
        if spec['kind'] == 'pose_dataset':
            try:
                stage = artifact_files.resolve(spec['stage_directory'])
                files = [stage.parent/'metadata.json', stage.parent/'images.parquet']
                before = [fingerprint(p) for p in files]
                readers[spec['name']] = PoseDatasetSourceReader(stage)
                if not artifact_files.equivalent(before, [fingerprint(p) for p in files]):
                    raise ValueError('Dataset index changed while opening it')
                roots[spec['name']] = before
            except Exception as exc:
                source_errors[spec['name']] = f'{type(exc).__name__}: {exc}'
    jobs, image_frames = [], []
    items = list(plan.itertuples(index=False))
    if progress is not None:
        items = progress(items)
    for item in items:
        manifest = manifests.get(item.performance_id)
        predictions, scene_error = None, None
        if item.plan_status == 'ready':
            try:
                if not artifact_files.equivalent(fingerprint(item.scene_path), json.loads(item.scene_fingerprint)):
                    raise ValueError('Scene changed after planning; rebuild plan in a new batch')
                # Projection needs only world maps/cameras/identities, never model tokens or RGB.
                with np.load(artifact_files.resolve(item.scene_path), allow_pickle=False) as saved:
                    predictions = {key:saved[key] for key in ['world_points_from_depth','extrinsic']}
                    if 'img_names' in saved.files:
                        predictions['img_names'] = saved['img_names']
                validate_scene(predictions, manifest)
            except Exception as exc:
                scene_error = f'{type(exc).__name__}: {exc}'
        for spec in sources:
            name, kind = spec['name'], spec['kind']
            job = dict(source=name, source_kind=kind, performance_id=item.performance_id, scene_path=item.scene_path,
                       n_images=item.n_images, job_status=item.plan_status, error=item.plan_error,
                       projection_path=None, processing_complete=False)
            coverage = None
            try:
                if item.plan_status != 'ready':
                    raise RuntimeError(item.plan_error or item.plan_status)
                if scene_error:
                    raise RuntimeError(scene_error)
                if name in source_errors:
                    raise FileNotFoundError(source_errors[name])
                reader, stage = readers[name], artifact_files.resolve(spec['stage_directory'])
                current_roots = [fingerprint(p['path']) for p in roots[name]]
                if not artifact_files.equivalent(current_roots, roots[name]):
                    raise ValueError('Dataset metadata/manifest changed; restart with a new batch')
                inputs = current_roots + [fingerprint(image_result_path(stage,*key)) for key in
                                           manifest.images[KEYS].itertuples(index=False,name=None)]
                load = lambda: reader.load(records=manifest.images)
                signature = _json(dict(algorithm_version=2, batch_version=1, source=spec,
                                      scene=fingerprint(item.scene_path), manifest=manifest.to_json(), inputs=inputs,
                                      extrinsic_convention='w2c'))
                digest = hashlib.sha256(item.performance_id.encode()).hexdigest()[:12]
                output = directory/name/f"{item.performance_id.replace('/', '_')}_{digest}.pkl"
                if output.exists():
                    projected = pd.read_pickle(artifact_files.resolve(output))
                    if (not artifact_files.equivalent(projected.attrs.get('batch_projection', {}).get('signature'), signature)
                            or projected.attrs.get('stage_space', {}).get('pose_policy')
                            != {'name': spec['policy'], **POLICIES[spec['policy']]}):
                        job['job_status'] = 'stale_inputs'
                        raise ValueError('Pose/scene inputs or score policy changed since this projection; choose a new batch snapshot')
                    status = 'reused'
                else:
                    source = load()
                    projected = project_source(source, predictions, manifest, policy=spec['policy'],
                                               correspondence=item.correspondence, extrinsic_convention='w2c')
                    projected.attrs['stage_space']['scene_path'] = item.scene_path
                    projected.attrs['stage_space']['scene_fingerprint'] = fingerprint(item.scene_path)
                    projected.attrs['batch_projection'] = dict(signature=signature, source=name, processing_snapshot=True)
                    status = 'projected'
                if not artifact_files.equivalent(inputs, [fingerprint(p['path']) for p in inputs]):
                    raise ValueError('Pose inputs changed during projection; retry in a new snapshot')
                if not artifact_files.equivalent(fingerprint(item.scene_path), json.loads(item.scene_fingerprint)):
                    raise ValueError('Scene changed during projection; rebuild plan')
                coverage = projection_coverage(projected, source_name=name)
                complete = not coverage.pose_image_status.isin(INCOMPLETE).any()
                projected.attrs['batch_projection']['processing_complete'] = bool(complete)
                if status == 'projected':
                    _atomic_pickle(projected, output)
                summary = projected.attrs['stage_space']['scale_imputation_summary']
                job.update(job_status=status if complete else status+'_pending', projection_path=str(output.resolve()),
                           source_version=projected.attrs['stage_space']['pose_source']['source_version'],
                           processing_complete=bool(complete), **summary,
                           n_imputed_total=summary['n_imputed_image']+summary['n_imputed_performance'],
                           imputation_rate=(summary['n_imputed_image']+summary['n_imputed_performance'])/summary['n_total'] if summary['n_total'] else np.nan)
                coverage['coverage_status'] = 'observed'
            except Exception as exc:
                if job['job_status'] == 'ready':
                    job['job_status'] = 'source_unavailable' if name in source_errors else 'error'
                job['error'] = f'{type(exc).__name__}: {exc}'
                if manifest is not None:
                    coverage = manifest.images[KEYS].copy()
                    coverage['frame_index'] = np.arange(len(coverage))
                    coverage['source'], coverage['source_kind'] = name, kind
                    coverage['pose_image_status'] = 'not_observed'
                    coverage['coverage_status'] = job['job_status']
                    for column in COUNTS:
                        coverage[column] = np.nan
            jobs.append(job)
            if coverage is not None:
                image_frames.append(coverage)
            report = pd.DataFrame(jobs)
            image_report = pd.concat(image_frames, ignore_index=True) if image_frames else pd.DataFrame()
            _csv(report, directory/'jobs.csv')
            _csv(image_report, directory/'image_coverage.csv')
        del predictions
    summary = corpus_report(report, image_report)
    _csv(summary, directory/'corpus_summary.csv')
    for name in names:
        # Inputs here describe processing completeness, not scientific QC acceptance.
        complete = report.loc[report.source.eq(name) & report.processing_complete
                              & report.projection_path.notna()].copy()
        _csv(complete, directory/f'complete_projection_inputs_{name}.csv')
    return report, image_report, summary
