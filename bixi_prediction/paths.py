"""Repository paths. The package lives in the repository root, so all paths start there."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
