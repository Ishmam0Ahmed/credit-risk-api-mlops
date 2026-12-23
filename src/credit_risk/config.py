"""Paths and settings. Everything tunable lives in ``params.yaml`` at the repo root."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("CREDIT_RISK_ROOT", Path(__file__).resolve().parents[2]))
MODELS_DIR = Path(os.environ.get("CREDIT_RISK_MODELS", ROOT / "models"))
REPORTS_DIR = ROOT / "reports"
PARAMS_PATH = ROOT / "params.yaml"


def load_params(path: str | Path | None = None) -> dict:
    with open(path or PARAMS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)
