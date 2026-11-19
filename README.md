# Stage occupation

Code companion for a study of stage-space occupation in performing-arts photographs.
The repository documents the full reconstruction, pose extraction, projection, QC
and analysis pipeline. Publication analyses use one fixed set of supplied rated
VGGT-Omega scenes, original ordered photographs, extracted MHR70 poses, audited
metadata and manual ratings.

**Code only:** photographs, research metadata, poses, scenes and numerical paper
outputs are not distributed. Notebooks contain no saved outputs or attachments.
The final publication input fingerprints and figure/table mapping remain pending.

## Setup

Create the dedicated analysis environment, or activate it if it already exists:

```bash
conda env create --file environment-analysis.yml
conda activate stage_occupation
python scripts/example_analysis.py
python -m pytest -q
python -m jupyter lab
```

Select `stage_occupation` as the notebook kernel. Copy [.env.example](.env.example)
to the ignored `.env` file and set the absolute paths to your supplied inputs.
Explicit process environment variables take precedence; restart kernels after
editing `.env`. Saved-data projection and analysis need no model backends or GPU.
See [reproduction](docs/reproduction.md) and [input contracts](data/README.md).

The synthetic example needs no research data and writes a new bundle under
`outputs/example/`. To rerun, pass `--output /another/new/directory`. Its reduced
25-draw bootstrap is only for the demo; publication settings remain unchanged.

## Pipeline

| Notebook in `experiments/stage_floor/` | Role |
|---|---|
| `01_vggt_inference.ipynb` | Reconstruction example; inference disabled by default |
| `02_pose_projection.ipynb` | Camera conventions, CPU projection and saved-scene inspection |
| `03_reconstruction_qc.ipynb` | Manual reviews, geometry diagnostics and body-scale QC |
| `04_prepare_occupation_analysis.ipynb` | Fixed venue cohort, reviewed scene decisions and occupation measurements |
| `05_occupation_descriptive.ipynb` | Descriptive tables and figures |
| `06_occupation_statistics.ipynb` | Venue/period/year models, contrasts and dispersion tests |
| `07_jardin_case_study.ipynb` | Jardin and Contes tordus case study, using notebook-06 exports |
| `08_venue_type_statistics.ipynb` | Venue-type models and venue random-intercept sensitivity |

[Photograph-to-pose processing](experiments/pose_dataset/README.md) documents SAM3,
SAM 3D Body and MoGe2 and includes extraction scripts. Inference requires separately
obtained backends and checkpoints; [inference setup](docs/inference.md) describes
known versions and unresolved GPU dependencies. Regenerated inputs do not inherit
the supplied scene reviews or replace the fixed publication corpus.

With supplied scenes and poses, start at **02**, then use **03–08**. Notebook 02
uses workbook order by default; its performance selection must match the intended
supplied corpus for a publication run. The audited venue-cohort CSV is supplied as
a fixed input, not regenerated here.

Generated outputs default to the ignored `outputs/stage_occupation/` tree. Set
`STAGE_OCCUPATION_PROJECTION_INPUT_DIR` to reuse a completed batch at notebook 04,
or `STAGE_OCCUPATION_ANALYSIS_DIR` to read a prepared analysis at 05–08. Exports
use new directories and reject overwriting earlier results. Saved source paths
remain in artifacts; configure input roots before generating projections/analysis.

[Scientific conventions](docs/methodology.md) specify units, identities, selection
and statistical settings. Tests retain [independent synthetic numerical
expectations](tests/fixtures/README.md). Full-corpus/GPU execution, final input
fingerprints and paper figure/table correspondence have not been verified here.
LDA, repeated-photo sampling and photographic metric validation are outside scope.

Code is under the [MIT license](LICENSE); external components retain their terms.
See [third-party notices](THIRD_PARTY_NOTICES.md).
