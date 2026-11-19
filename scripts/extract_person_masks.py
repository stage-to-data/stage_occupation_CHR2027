#!/usr/bin/env python3
"""Extract person/screen masks for the configured pose-dataset sample."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments.pose_dataset.cli import main

if __name__ == "__main__":
    main("masks")
