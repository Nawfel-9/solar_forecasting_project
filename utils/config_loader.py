"""Settings of config.yaml, and the folders of the project."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

PREPARED = ROOT / "data" / "preprocessed"  # energy_generated.csv, energy_consumed.csv, energy_cost.csv
ARTIFACTS = ROOT / "models" / "artifacts"
FIGURES = ROOT / "reports" / "figures"
