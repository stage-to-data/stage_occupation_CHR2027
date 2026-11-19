"""Create a small synthetic occupation-analysis bundle without images or models."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(folder))
import numpy as np
import pandas as pd
from experiments.stage_floor.occupation import AnalysisSettings, prepare_occupation, save_analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/example")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    template = rng.normal(0, 0.15, (70, 3))
    rows = []
    for performance in range(6):
        year = 2000 + performance
        for photo in range(12):
            anchors = rng.normal(size=(2 + performance % 3, 3))
            rows.append(dict(
                performance_id=f"AVIGNON_{year}_synthetic/performance{performance}",
                img_name=f"photo{photo}.jpg", location=f"Synthetic venue {performance % 2}",
                period="early" if performance < 3 else "late",
                projected_actor_positions=list(anchors),
                projected_3D_kps=[template + anchor for anchor in anchors],
                projected_forward_dirs=[np.array([np.sin(photo + a), 0., np.cos(photo + a)])
                                        for a in range(len(anchors))]))
    # Reduced bootstrap count is exclusive to this synthetic demonstration.
    bundle = prepare_occupation(pd.DataFrame(rows), AnalysisSettings(n_boot=25))
    bundle["metadata"]["example"] = "synthetic data; not a research result"
    save_analysis(bundle, args.output)
    print(f"Saved {len(bundle['images'])} synthetic photographs to {args.output}")


if __name__ == "__main__":
    main()
