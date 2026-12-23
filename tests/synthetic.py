"""Kaggle-shaped synthetic applicants, so the training pipeline can be tested without the real data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from credit_risk.contract import CATEGORIES


def make_raw(n: int, seed: int = 0, with_target: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    def cat(values, p=None):
        return pd.Categorical(rng.choice(values, n, p=p), categories=list(values))

    def maybe_nan(x, share):
        x = x.astype("float32")
        x[rng.random(n) < share] = np.nan
        return x

    income = rng.lognormal(12, 0.5, n).astype("float32")
    credit = (income * rng.uniform(1, 6, n)).astype("float32")
    employed = -rng.integers(30, 12000, n)
    employed[rng.random(n) < 0.18] = 365243
    ext2 = rng.beta(4, 3, n)
    ext3 = rng.beta(4, 3, n)
    df = pd.DataFrame({
        "SK_ID_CURR": np.arange(100000, 100000 + n, dtype="int32"),
        "CODE_GENDER": cat(["F", "M"], [0.65, 0.35]),
        "NAME_CONTRACT_TYPE": cat(CATEGORIES["contract_type"], [0.9, 0.1]),
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": maybe_nan(credit / rng.uniform(10, 40, n), 0.001),
        "AMT_GOODS_PRICE": maybe_nan(credit * rng.uniform(0.8, 1.0, n), 0.001),
        "DAYS_BIRTH": -rng.integers(7500, 25000, n),
        "DAYS_EMPLOYED": employed,
        "NAME_INCOME_TYPE": cat(CATEGORIES["income_type"][:4]),
        "NAME_EDUCATION_TYPE": cat(CATEGORIES["education"][:4]),
        "NAME_FAMILY_STATUS": cat(CATEGORIES["family_status"][:5]),
        "NAME_HOUSING_TYPE": cat(CATEGORIES["housing_type"]),
        "OCCUPATION_TYPE": pd.Categorical(
            np.where(rng.random(n) < 0.3, None, rng.choice(CATEGORIES["occupation"], n)),
            categories=list(CATEGORIES["occupation"])),
        "FLAG_OWN_CAR": cat(["N", "Y"]),
        "FLAG_OWN_REALTY": cat(["N", "Y"]),
        "OWN_CAR_AGE": maybe_nan(rng.integers(0, 30, n), 0.6),
        "CNT_CHILDREN": rng.integers(0, 4, n).astype("int8"),
        "CNT_FAM_MEMBERS": rng.integers(1, 6, n).astype("float32"),
        "REGION_POPULATION_RELATIVE": rng.uniform(0.001, 0.07, n).astype("float32"),
        "REGION_RATING_CLIENT_W_CITY": rng.integers(1, 4, n).astype("int8"),
        "DAYS_ID_PUBLISH": -rng.integers(0, 7000, n),
        "DAYS_REGISTRATION": -rng.integers(0, 20000, n).astype("float32"),
        "DAYS_LAST_PHONE_CHANGE": -rng.integers(0, 4000, n).astype("float32"),
        "EXT_SOURCE_1": maybe_nan(rng.beta(4, 3, n), 0.55),
        "EXT_SOURCE_2": maybe_nan(ext2, 0.002),
        "EXT_SOURCE_3": maybe_nan(ext3, 0.2),
        "AMT_REQ_CREDIT_BUREAU_YEAR": maybe_nan(rng.integers(0, 6, n), 0.13),
        "ORGANIZATION_TYPE": cat(["Business Entity Type 3", "XNA", "Self-employed"]),
        "DEF_30_CNT_SOCIAL_CIRCLE": rng.integers(0, 3, n).astype("float32"),
        "OBS_30_CNT_SOCIAL_CIRCLE": rng.integers(0, 10, n).astype("float32"),
        "FLAG_DOCUMENT_3": rng.integers(0, 2, n).astype("int8"),
    })
    if with_target:
        logit = -2.4 - 4.0 * (ext2 - 0.57) - 3.0 * (ext3 - 0.57) + 0.15 * (credit / income - 3)
        df.insert(1, "TARGET", (rng.random(n) < 1 / (1 + np.exp(-logit))).astype("int8"))
    return df
