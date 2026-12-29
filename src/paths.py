"""Project paths shared by replay, inference and data preparation."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
