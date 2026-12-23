"""Feature engineering: contract fields -> model matrix.

This is the only place features are computed. Training calls it on Kaggle rows converted with
``contract.from_kaggle``; the API calls it on validated requests. The browser demo re-implements
these same formulas in JavaScript, and ``tests/test_web_export.py`` checks the two agree.

Every operation is row-wise (no statistics learned from the data), so a single request gets
exactly the features it would have had inside a training batch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .contract import CATEGORIES

# Model inputs, in order. (feature name, human label shown in reason codes)
FEATURES: list[tuple[str, str]] = [
    ("ext_source_1", "external score 1"),
    ("ext_source_2", "external score 2"),
    ("ext_source_3", "external score 3"),
    ("ext_mean", "average external score"),
    ("ext_min", "lowest external score"),
    ("ext_weighted", "weighted external score"),
    ("ext_missing", "external scores missing"),
    ("credit_amount", "loan amount"),
    ("annuity", "yearly repayment"),
    ("goods_price", "goods price"),
    ("income_total", "income"),
    ("credit_to_income", "loan amount vs income"),
    ("annuity_to_income", "repayment vs income"),
    ("credit_term", "loan term (amount / repayment)"),
    ("goods_to_credit", "goods price vs loan amount"),
    ("income_per_person", "income per family member"),
    ("age_years", "age"),
    ("years_employed", "years employed"),
    ("not_employed", "not employed"),
    ("employed_share_of_life", "years employed vs age"),
    ("car_age_years", "car age"),
    ("owns_car", "owns a car"),
    ("owns_realty", "owns property"),
    ("children", "children"),
    ("family_members", "family members"),
    ("region_population_relative", "region population"),
    ("region_rating", "region rating"),
    ("years_since_id_change", "years since ID reissued"),
    ("years_since_registration_change", "years since registration changed"),
    ("days_since_phone_change", "days since phone changed"),
    ("bureau_enquiries_last_year", "credit-bureau enquiries last year"),
    ("contract_type", "contract type"),
    ("income_type", "income type"),
    ("education", "education"),
    ("family_status", "family status"),
    ("housing_type", "housing"),
    ("occupation", "occupation"),
]
FEATURE_NAMES = [f for f, _ in FEATURES]
FEATURE_LABELS = dict(FEATURES)
CATEGORICAL_FEATURES = [f for f in FEATURE_NAMES if f in CATEGORIES]

# Which contract fields feed each feature: used to roll explanations up to the fields a user typed.
FEATURE_SOURCES: dict[str, list[str]] = {
    "ext_mean": ["ext_source_1", "ext_source_2", "ext_source_3"],
    "ext_min": ["ext_source_1", "ext_source_2", "ext_source_3"],
    "ext_weighted": ["ext_source_1", "ext_source_2", "ext_source_3"],
    "ext_missing": ["ext_source_1", "ext_source_2", "ext_source_3"],
    "credit_to_income": ["credit_amount", "income_total"],
    "annuity_to_income": ["annuity", "income_total"],
    "credit_term": ["credit_amount", "annuity"],
    "goods_to_credit": ["goods_price", "credit_amount"],
    "income_per_person": ["income_total", "family_members"],
    "not_employed": ["years_employed"],
    "employed_share_of_life": ["years_employed", "age_years"],
}

# ext_weighted: a fixed blend of the three bureau scores (weights chosen a priori, not fitted).
EXT_WEIGHTS = (2.0, 3.0, 4.0)


def _col(frame: pd.DataFrame, name: str) -> np.ndarray:
    return frame[name].to_numpy(dtype="float64", na_value=np.nan)


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    return np.where(np.isfinite(r), r, np.nan)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Contract-shaped DataFrame -> float64 feature matrix with columns ``FEATURE_NAMES``.

    Categorical fields become integer codes in the fixed order of ``contract.CATEGORIES``
    (unknown or missing -> NaN), which LightGBM treats as categorical splits. Written with plain
    numpy so one request takes well under a millisecond.
    """
    f: dict[str, np.ndarray] = {}
    e1, e2, e3 = (_col(frame, c) for c in ("ext_source_1", "ext_source_2", "ext_source_3"))
    ext = np.column_stack([e1, e2, e3])
    present = ~np.isnan(ext)
    n_present = present.sum(axis=1)
    filled = np.where(present, ext, 0.0)
    has = n_present > 0
    safe_n = np.where(has, n_present, 1)
    f["ext_source_1"], f["ext_source_2"], f["ext_source_3"] = e1, e2, e3
    f["ext_mean"] = np.where(has, filled.sum(axis=1) / safe_n, np.nan)
    f["ext_min"] = np.where(has, np.where(present, ext, np.inf).min(axis=1), np.nan)
    w = np.array(EXT_WEIGHTS)
    den = (present * w).sum(axis=1)
    f["ext_weighted"] = np.where(den > 0, (filled * w).sum(axis=1) / np.where(den > 0, den, 1.0), np.nan)
    f["ext_missing"] = (3 - n_present).astype("float64")

    for c in ("credit_amount", "annuity", "goods_price", "income_total"):
        f[c] = _col(frame, c)
    f["credit_to_income"] = _ratio(f["credit_amount"], f["income_total"])
    f["annuity_to_income"] = _ratio(f["annuity"], f["income_total"])
    f["credit_term"] = _ratio(f["credit_amount"], f["annuity"])
    f["goods_to_credit"] = _ratio(f["goods_price"], f["credit_amount"])
    fam = _col(frame, "family_members")
    f["income_per_person"] = _ratio(f["income_total"], fam)

    f["age_years"] = _col(frame, "age_years")
    f["years_employed"] = _col(frame, "years_employed")
    f["not_employed"] = np.isnan(f["years_employed"]).astype("float64")
    f["employed_share_of_life"] = _ratio(f["years_employed"], f["age_years"])
    f["car_age_years"] = _col(frame, "car_age_years")
    f["owns_car"] = _col(frame, "owns_car")
    f["owns_realty"] = _col(frame, "owns_realty")
    f["children"] = _col(frame, "children")
    f["family_members"] = fam
    for c in (
        "region_population_relative", "region_rating", "years_since_id_change",
        "years_since_registration_change", "days_since_phone_change", "bureau_enquiries_last_year",
    ):
        f[c] = _col(frame, c)

    for c, values in CATEGORIES.items():
        codes = {v: float(i) for i, v in enumerate(values)}
        f[c] = np.array([codes.get(v, np.nan) for v in frame[c].tolist()], dtype="float64")
    return pd.DataFrame(f, index=frame.index, columns=FEATURE_NAMES)
