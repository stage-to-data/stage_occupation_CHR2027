#!/usr/bin/env python3
"""Estimate body poses from the configured saved person masks."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments.pose_dataset.cli import main

if __name__ == "__main__":
    main("poses")
