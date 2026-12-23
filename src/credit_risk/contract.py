"""The data contract: what a client must send to score one loan applicant.

The same contract is used three ways:

* the API validates every request against :class:`Applicant` (bad input gets a 422, never a score);
* training converts Kaggle's raw columns into this shape with :func:`from_kaggle` before any
  feature engineering, so the training and serving code paths are identical;
* the drift monitor compares live traffic with training data field by field.

Field names are plain English with explicit units, not Kaggle's ``DAYS_EMPLOYED``-style columns.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

CONTRACT_TYPES = ("Cash loans", "Revolving loans")
INCOME_TYPES = (
    "Working", "Commercial associate", "Pensioner", "State servant",
    "Unemployed", "Student", "Businessman", "Maternity leave",
)
EDUCATION = (
    "Secondary / secondary special", "Higher education", "Incomplete higher",
    "Lower secondary", "Academic degree",
)
FAMILY_STATUS = (
    "Married", "Single / not married", "Civil marriage", "Separated", "Widow", "Unknown",
)
HOUSING = (
    "House / apartment", "With parents", "Municipal apartment", "Rented apartment",
    "Office apartment", "Co-op apartment",
)
OCCUPATIONS = (
    "Laborers", "Sales staff", "Core staff", "Managers", "Drivers", "High skill tech staff",
    "Accountants", "Medicine staff", "Security staff", "Cooking staff", "Cleaning staff",
    "Private service staff", "Low-skill Laborers", "Waiters/barmen staff", "Secretaries",
    "Realty agents", "HR staff", "IT staff",
)

# Categorical fields and their allowed values, in a fixed order. The order defines the integer
# codes the model sees, so it must never change for a trained model (it is stored with the model).
CATEGORIES: dict[str, tuple[str, ...]] = {
    "contract_type": CONTRACT_TYPES,
    "income_type": INCOME_TYPES,
    "education": EDUCATION,
    "family_status": FAMILY_STATUS,
    "housing_type": HOUSING,
    "occupation": OCCUPATIONS,
}

EXAMPLE = {
    "contract_type": "Cash loans",
    "income_total": 180000.0,
    "credit_amount": 675000.0,
    "annuity": 34600.5,
    "goods_price": 675000.0,
    "age_years": 41.2,
    "years_employed": 6.5,
    "income_type": "Working",
    "education": "Secondary / secondary special",
    "family_status": "Married",
    "housing_type": "House / apartment",
    "occupation": "Drivers",
    "owns_car": True,
    "owns_realty": True,
    "car_age_years": 9.0,
    "children": 1,
    "family_members": 3,
    "region_population_relative": 0.0188,
    "region_rating": 2,
    "years_since_id_change": 9.4,
    "years_since_registration_change": 13.1,
    "days_since_phone_change": 620.0,
    "ext_source_1": None,
    "ext_source_2": 0.61,
    "ext_source_3": 0.53,
    "bureau_enquiries_last_year": 1.0,
}


class Applicant(BaseModel):
    """One loan application, as filled in on the application form."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE})

    contract_type: Literal[CONTRACT_TYPES] = Field(description="Cash loan or revolving credit line")
    income_total: float = Field(gt=0, le=1e9, description="Declared annual income")
    credit_amount: float = Field(gt=0, le=1e8, description="Loan amount requested")
    annuity: float | None = Field(None, gt=0, le=1e7, description="Yearly repayment (annuity)")
    goods_price: float | None = Field(None, gt=0, le=1e8, description="Price of the goods the loan is for")
    age_years: float = Field(ge=18, le=100, description="Applicant age in years")
    years_employed: float | None = Field(
        None, ge=0, le=60, description="Years in current job; null if not employed (e.g. pensioner)"
    )
    income_type: Literal[INCOME_TYPES]
    education: Literal[EDUCATION]
    family_status: Literal[FAMILY_STATUS]
    housing_type: Literal[HOUSING]
    occupation: Literal[OCCUPATIONS] | None = Field(None, description="Null if not given")
    owns_car: bool
    owns_realty: bool
    car_age_years: float | None = Field(None, ge=0, le=100)
    children: int = Field(ge=0, le=30)
    family_members: int | None = Field(None, ge=1, le=40)
    region_population_relative: float = Field(gt=0, le=0.1, description="Normalised population of the home region")
    region_rating: Literal[1, 2, 3] = Field(description="Lender's rating of the home region and city (1 = best)")
    years_since_id_change: float = Field(ge=0, le=100, description="Years since the ID document was last reissued")
    years_since_registration_change: float = Field(ge=0, le=100, description="Years since registration last changed")
    days_since_phone_change: float | None = Field(None, ge=0, le=20000)
    ext_source_1: float | None = Field(None, ge=0, le=1, description="External credit-bureau score 1 (0-1)")
    ext_source_2: float | None = Field(None, ge=0, le=1, description="External credit-bureau score 2 (0-1)")
    ext_source_3: float | None = Field(None, ge=0, le=1, description="External credit-bureau score 3 (0-1)")
    bureau_enquiries_last_year: float | None = Field(None, ge=0, le=100)


FIELDS: list[str] = list(Applicant.model_fields)
NUMERIC_FIELDS = [f for f in FIELDS if f not in CATEGORIES and f not in ("owns_car", "owns_realty")]
BOOL_FIELDS = ["owns_car", "owns_realty"]


def _nan_to_none(v):
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def from_kaggle(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert Kaggle ``application_*.csv`` columns into contract fields (one row per applicant).

    Unit conversions: Kaggle stores dates as negative day offsets from the application date.
    ``DAYS_EMPLOYED == 365243`` is Kaggle's code for "not employed" and becomes null.
    """
    days = 365.25
    emp = raw["DAYS_EMPLOYED"].astype("float64")
    out = pd.DataFrame(
        {
            "contract_type": raw["NAME_CONTRACT_TYPE"].astype("object"),
            "income_total": raw["AMT_INCOME_TOTAL"].astype("float64"),
            "credit_amount": raw["AMT_CREDIT"].astype("float64"),
            "annuity": raw["AMT_ANNUITY"].astype("float64"),
            "goods_price": raw["AMT_GOODS_PRICE"].astype("float64"),
            "age_years": (-raw["DAYS_BIRTH"].astype("float64") / days).round(2),
            "years_employed": (-emp.where(emp != 365243) / days).clip(lower=0).round(2),
            "income_type": raw["NAME_INCOME_TYPE"].astype("object"),
            "education": raw["NAME_EDUCATION_TYPE"].astype("object"),
            "family_status": raw["NAME_FAMILY_STATUS"].astype("object"),
            "housing_type": raw["NAME_HOUSING_TYPE"].astype("object"),
            "occupation": raw["OCCUPATION_TYPE"].astype("object"),
            "owns_car": raw["FLAG_OWN_CAR"].astype("object") == "Y",
            "owns_realty": raw["FLAG_OWN_REALTY"].astype("object") == "Y",
            "car_age_years": raw["OWN_CAR_AGE"].astype("float64"),
            "children": raw["CNT_CHILDREN"].astype("int64"),
            "family_members": raw["CNT_FAM_MEMBERS"].astype("float64"),
            "region_population_relative": raw["REGION_POPULATION_RELATIVE"].astype("float64").round(6),
            "region_rating": raw["REGION_RATING_CLIENT_W_CITY"].astype("int64"),
            "years_since_id_change": (-raw["DAYS_ID_PUBLISH"].astype("float64") / days).round(2),
            "years_since_registration_change": (-raw["DAYS_REGISTRATION"].astype("float64") / days).round(2),
            "days_since_phone_change": -raw["DAYS_LAST_PHONE_CHANGE"].astype("float64") + 0.0,
            "ext_source_1": raw["EXT_SOURCE_1"].astype("float64").round(6),
            "ext_source_2": raw["EXT_SOURCE_2"].astype("float64").round(6),
            "ext_source_3": raw["EXT_SOURCE_3"].astype("float64").round(6),
            "bureau_enquiries_last_year": raw["AMT_REQ_CREDIT_BUREAU_YEAR"].astype("float64"),
        }
    )
    return out[FIELDS]


def to_records(frame: pd.DataFrame) -> list[dict]:
    """Contract-shaped DataFrame -> list of JSON-ready dicts (NaN becomes null)."""
    recs = []
    for row in frame[FIELDS].to_dict(orient="records"):
        rec = {}
        for k, v in row.items():
            v = _nan_to_none(v.item() if hasattr(v, "item") else v)
            if k in ("children", "region_rating", "family_members") and v is not None:
                v = int(v)
            if k in BOOL_FIELDS:
                v = bool(v)
            rec[k] = v
        recs.append(rec)
    return recs


def validate_frame(frame: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """Validate every row against the contract. Returns (is_valid mask, first error per bad row)."""
    ok, errors = [], []
    for rec in to_records(frame):
        try:
            Applicant.model_validate(rec)
            ok.append(True)
        except Exception as e:  # pydantic.ValidationError
            ok.append(False)
            errs = e.errors() if hasattr(e, "errors") else [{"loc": ["?"], "msg": str(e)}]
            errors.append(f"{errs[0]['loc'][0]}: {errs[0]['msg']}")
    return pd.Series(ok, index=frame.index), errors


def applicants_to_frame(applicants: list[Applicant] | list[dict]) -> pd.DataFrame:
    """Validated request objects -> contract-shaped DataFrame (None becomes NaN)."""
    rows = [a.model_dump() if isinstance(a, BaseModel) else dict(a) for a in applicants]
    cols = {}
    for c in FIELDS:
        vals = [r.get(c) for r in rows]
        if c in BOOL_FIELDS:
            cols[c] = np.array(vals, dtype=bool)
        elif c in NUMERIC_FIELDS:
            cols[c] = np.array([np.nan if v is None else v for v in vals], dtype="float64")
        else:
            cols[c] = np.array(vals, dtype=object)
    return pd.DataFrame(cols, columns=FIELDS)
