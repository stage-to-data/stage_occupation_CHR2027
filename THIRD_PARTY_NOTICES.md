# Third-party references

The researcher's code in this repository is provided under MIT. External models,
weights and source checkouts are not included and retain their upstream terms.

- **VGGT-Omega**: optional reconstruction backend. The inspected checkout is
  `facebookresearch/vggt-omega` at `39a0cb8af88554f15ddcb5354cd52bde588fa014`.
  Its local `LICENSE` identifies the FAIR Noncommercial Research License. Obtain
  and review that license with the backend; the MIT license here does not apply
  to VGGT-Omega code or checkpoints.
- **Image-shape conventions**: the local helpers in
  `src/perf_analytics/stage_space/geometry.py` were implemented afresh from the
  patch-grid calculations and are inspired by VGGT-Omega preprocessing, as stated
  in their source comment. They use scalar arithmetic and Python rounding rather
  than copying the upstream helper implementation. Numerical compatibility was
  checked against the source implementation across representative dimensions.
- **MHR70**: visualization constants describe factual body-joint indices and anatomical
  connections from the existing SAM-3D-Body metadata. They match the original
  conventions exactly. No model implementation, weights or metadata source file
  from that checkout is distributed.
- **SAM3, SAM 3D Body and MoGe2**: optional externally obtained segmentation,
  body-pose and camera-estimation backends. Only local adapters and the
  researcher's extraction workflow are included. Backend code, checkpoints and
  model assets retain their upstream terms and are not distributed. The inspected
  SAM3 source is `f0399e7fce242a6b777286124b0c41cee91c28f6`; installed MoGe source
  is `07444410f1e33f402353b99d6ccd26bd31e469e8`. The upstream SAM 3D Body revision
  is unknown. See `docs/inference.md` for provenance limitations.
- **Python libraries**: NumPy, pandas, SciPy, statsmodels, patsy, scikit-learn,
  plotting/notebook packages and the other declared dependencies retain their
  respective licenses.

Photographs and research artifacts are not covered by this repository's code
license and are not supplied. The original notebook outputs were removed.

The study code was extracted from the `perf_analytics` development working tree
(base commit `fe56bd42d27983859476a5c7a10f9167128a2b86`), including relevant
uncommitted changes. Independent synthetic-reference source hashes remain in
`tests/fixtures/synthetic_reference.json`; historical extraction logs are not
required to run the companion.
