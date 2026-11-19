"""One publication corpus: rated VGGT scenes and the supplied MHR70 poses."""
from copy import deepcopy
import json
from pathlib import Path

from perf_analytics.config.paths import CRDL_POSE_DATASET, OUTPUT_ROOT, RESULTS_FOLDER
from perf_analytics.config.settings import get_setting
from perf_analytics import provenance as artifact_files

_corrections = get_setting('STAGE_OCCUPATION_METADATA_CORRECTIONS')
METADATA_CORRECTIONS_PATH = artifact_files.resolve(Path(_corrections).expanduser()) if _corrections else None

# Researcher choices: strict score > threshold, in addition to the on-stage label.
# None disables the additional confidence cut.
DETECTION_SCORE_GT = 0.8

POLICIES = {
    "on_stage": {"stage_status": "on_stage",
                 "score_column": "segmentation_score" if DETECTION_SCORE_GT is not None else None,
                 "score_gt": DETECTION_SCORE_GT},
}

PROJECTION_BATCH_DIR = OUTPUT_ROOT / 'projections'
# Readers can reuse an external batch; notebook 02 still writes under OUTPUT_ROOT.
PROJECTION_INPUT_DIR = artifact_files.resolve(Path(get_setting('STAGE_OCCUPATION_PROJECTION_INPUT_DIR',
                                          str(PROJECTION_BATCH_DIR))).expanduser())
ANALYSIS_DIR = artifact_files.resolve(Path(get_setting('STAGE_OCCUPATION_ANALYSIS_DIR',
                                  str(OUTPUT_ROOT / 'analysis'))).expanduser())
POSE_DIRECTORY = artifact_files.resolve(Path(get_setting('STAGE_OCCUPATION_POSES',
                                    str(CRDL_POSE_DATASET / 'poses'))).expanduser())
MANUAL_ASSESSMENTS = artifact_files.resolve(Path(get_setting('STAGE_OCCUPATION_MANUAL_ASSESSMENTS',
    str(RESULTS_FOLDER / 'vggt_manual_assessments.csv'))).expanduser())
_POSE_SOURCE = dict(name='poses', kind='pose_dataset',
                    stage_directory=str(POSE_DIRECTORY), policy='on_stage')


def saved_pose_source_name(batch_directory):
    """Read the single pose-dataset identifier, retaining saved artifact names."""
    path = artifact_files.resolve(artifact_files.resolve(batch_directory) / 'batch_spec.json')
    if not path.is_file():
        raise FileNotFoundError(f'Run notebook 02 first: {path}')
    sources = [spec for spec in json.loads(path.read_text())['sources']
               if spec.get('kind') == 'pose_dataset']
    if len(sources) != 1 or sources[0].get('policy') != 'on_stage':
        raise ValueError('Publication batches require exactly one on-stage pose dataset')
    name = sources[0]['name']
    if not isinstance(name, str) or not name or name in {'.', '..'} or any(c in name for c in '/\\'):
        raise ValueError('Invalid saved pose-source identifier')
    return name


def pose_source(batch_directory=None):
    """Configure the publication poses; preserve an existing batch's source name."""
    spec = deepcopy(_POSE_SOURCE)
    if batch_directory is not None and (artifact_files.resolve(batch_directory) / 'batch_spec.json').is_file():
        spec['name'] = saved_pose_source_name(batch_directory)
    return spec


def pose_source_version(spec):
    """Read source identity from the supplied artifact, without a run-name setting."""
    if spec['kind'] != 'pose_dataset':
        raise ValueError('The publication workflow requires the supplied pose dataset')
    metadata = Path(spec['stage_directory']).parent / 'metadata.json'
    version = json.loads(artifact_files.resolve(metadata).read_text())['dataset_version']
    if not isinstance(version, str) or not version.strip():
        raise ValueError('Pose dataset metadata needs a source identifier')
    return version
