"""Load the Kaggle extract, check it is the file the notebook produced, and split it."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .contract import from_kaggle


@dataclass
class Splits:
    train: pd.DataFrame       # contract-shaped fields
    valid: pd.DataFrame
    test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series
    gender_test: pd.Series    # audit only: never a model input
    gender_valid: pd.Series
    data_md5: str


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(data_dir: str | Path, name: str = "application_train") -> tuple[pd.DataFrame, str]:
    data_dir = Path(data_dir)
    path = data_dir / f"{name}_subset.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run notebooks/data_extract.ipynb on Kaggle and unzip "
            f"credit_risk_api_data.zip into {data_dir}/ (see README, 'Reproduce')."
        )
    digest = md5(path)
    info_path = data_dir / "extract_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        key = "train" if name == "application_train" else "test"
        expected = info.get(key, {}).get("md5")
        if expected and expected != digest:
            raise ValueError(f"{path.name}: md5 {digest} does not match extract_info.json ({expected})")
    return pd.read_parquet(path), digest


def make_splits(data_dir: str | Path, valid_size: float, test_size: float, seed: int) -> Splits:
    raw, digest = load_raw(data_dir)
    fields = from_kaggle(raw)
    y = raw["TARGET"].astype(int)
    gender = raw["CODE_GENDER"].astype(str)
    idx_train, idx_rest = train_test_split(
        raw.index, test_size=valid_size + test_size, random_state=seed, stratify=y
    )
    idx_valid, idx_test = train_test_split(
        idx_rest, test_size=test_size / (valid_size + test_size), random_state=seed, stratify=y[idx_rest]
    )
    return Splits(
        train=fields.loc[idx_train], valid=fields.loc[idx_valid], test=fields.loc[idx_test],
        y_train=y[idx_train], y_valid=y[idx_valid], y_test=y[idx_test],
        gender_test=gender[idx_test], gender_valid=gender[idx_valid], data_md5=digest,
    )
