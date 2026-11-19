# Project context

stage-occupation is the code-only companion for a performing-arts photograph
study. It contains reconstruction/projection/QC notebooks 01–03 and the main
occupation, Jardin and venue-type analysis notebooks 04–08. No research data or images may
be distributed. The publication uses the supplied rated VGGT scenes and extracted
poses as one corpus. All eight notebooks and `experiments/pose_dataset/` document the full pipeline.
Notebook 01 is optional, with inference disabled by default.
Publication input fingerprints and the final figure/table mapping remain pending.

- `src/perf_analytics/`: shared geometry, pose artifact readers and metrics.
- `experiments/stage_floor/`: study code and notebooks.
- `scripts/`: pose extraction entry points and synthetic analysis example.
- `experiments/pose_dataset/`: optional photograph processing; GPU environment
  pins are deferred and the SAM 3D Body upstream revision is unknown.
- `external/`: separately obtained inference backends; not distributed.
- `src/perf_analytics/provenance.py`: fixed-path content checks; original source
  paths remain in saved artifacts. There is no relocation or cohort-generation tool.
- `outputs/`: ignored local outputs; `results/generated/` remains ignored for older artifacts.

Use the dedicated `stage_occupation` conda environment for companion analysis and
validation. Keep the broader `perf_analytics` research environment unchanged.
Do not change or install into an environment without asking. Do not publish or
add a remote without explicit instruction.

# Working approach

Inspect code and consumers before changing interfaces. Make focused, incremental
changes. Preserve artifact compatibility and source provenance. Keep image
identity `(performance_id, img_name)` explicit, and validate uniqueness and join
cardinality. Preserve source/detection identities and actor-array alignment.

During structural refactoring preserve formulas, sampling, exclusions,
thresholds, grouping, random seeds and model settings unless explicitly asked
to change them. State bounding-box formats, coordinates, units and identifiers.
Report suspected scientific or numerical bugs separately from structural work.

# Notebooks and validation

Preserve cell order, markdown and metadata unless the task requires changes.
Keep distributed notebooks free of research outputs, image attachments and saved
widget state because images and data are not licensed for redistribution. Avoid
re-executing whole notebooks merely to change imports.

Use existing checks and small representative inputs. Compare numerical changes
with the source implementation. Full-corpus inference and paid calls require an
explicit request. State what was checked and what remains unverified. Numerical
regressions use fixed synthetic expectations under `tests/fixtures/` and independent
invariants. Do not restore archived notebook implementations to the companion.
