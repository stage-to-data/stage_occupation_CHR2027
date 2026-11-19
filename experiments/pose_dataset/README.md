# Optional photograph-to-pose processing

This workflow reproduces the development pipeline's SAM3 person/screen masks,
followed by mask-guided SAM 3D Body ViT-H with MoGe2 camera estimation. It is
optional: the publication analysis uses the supplied reconstructions, ratings
and poses. Regenerated outputs do not automatically become publication inputs.

Copy `config.example.json` to a local file and set its `sample_path` to an
externally supplied frozen CSV relative to `STAGE_OCCUPATION_CORPUS_ROOT`.
The manifest must contain unique `(performance_id, img_name)` identities. All
source rows, columns and ordering are retained; the extraction applies no
performance, actor, quality or sampling filter. Use the exact publication pose
manifest when reproducing those inputs. No manifest is distributed here.

Choose a new output root with `STAGE_OCCUPATION_POSE_DATASET`. The resulting
directory is `<output root>/<dataset_version>/`. The version is an artifact
identifier for its configuration and source manifest, not another corpus.
Existing extraction specifications cannot be changed in place.

```bash
python scripts/extract_person_masks.py --config /path/to/config.json --dry-run
python scripts/extract_person_masks.py --config /path/to/config.json
python scripts/extract_body_poses.py --config /path/to/config.json --dry-run
python scripts/extract_body_poses.py --config /path/to/config.json
```

Dry runs validate the input manifest, images and configuration without loading
models, downloading checkpoints or writing outputs. The pose dry run also needs
completed mask files. JSON preflight needs only the core environment; YAML config
support requires PyYAML. Both scripts support `--resume`: successes, including
empty images, are reused; failed/missing attempts are retried. Changed source
masks invalidate dependent pose results. Completed resumes do not load models.
Extraction uses one image at a time, a single-writer lock and atomic per-image
Parquet writes. Locking currently targets POSIX systems (`fcntl`).

Settings are unchanged: SAM3 prompts `[person, screen]`, resolution 1008,
segmentation threshold 0.5; mask-guided SAM 3D Body ViT-H, body-only inference,
MoGe2 FOV, no separate detector/segmentor and no EXIF camera intrinsics. Every
detected person is retained. A person box fully inside any screen box expanded
by 5 pixels is labelled `off_stage`; other persons are `on_stage`. This is a
geometric heuristic, not validated actor/audience identity. The analysis's
strictly-greater-than-0.8 score filter is applied later, during projection.

Outputs use the existing schema-3 pose artifact contract:

```text
<output root>/<dataset_version>/
  metadata.json
  images.parquet
  masks/<performance_id>/<img_name>.parquet
  poses/<performance_id>/<img_name>.parquet
```

Full image filenames are retained, including extensions. Person identity is
`(performance_id, img_name, detection_id)` within an extraction; IDs do not track
people across photographs. Mask/box order and pose count/order are checked before
attaching outputs. Failed/empty images remain explicit observations. Quality
measurements retain the original unclipped xyxy box-area fraction and strict
interior keypoint rule (`<=0` or `>=W/H` counts as outside). Coordinates are
original-image pixels, MHR70 local 3D and camera translation in unmodified model
units, and global ZYX Euler radians. No stage coordinates are inferred here.

Point `STAGE_OCCUPATION_POSES` explicitly at the resulting `poses/` directory to
use regenerated poses for a separate reproduction attempt. Supplied publication
inputs are never selected or replaced automatically.

Inference needs separately obtained `external/sam3/`,
`external/sam-3d-body/`, MoGe2, their dependencies, weights and model access.
The `photo-processing` extra provides PyYAML and COCO RLE support; it is **not** a
complete GPU installation. See [inference setup](../../docs/inference.md) for
dependency requirements and limitations. Exact GPU environment pins and checkpoint
revisions remain pending. The upstream SAM 3D Body source revision is
unknown; available source can be hashed without inventing an upstream revision.
