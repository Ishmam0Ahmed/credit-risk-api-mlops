import numpy as np
import pandas as pd
import pytest

from credit_risk.contract import from_kaggle
from credit_risk.drift import build_reference, drift_report, psi, status

from .synthetic import make_raw


def test_psi_basics():
    assert psi([0.25] * 4, [0.25] * 4) == pytest.approx(0.0)
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.25
    assert status(0.05) == "stable" and status(0.2) == "moderate" and status(0.3) == "major"


@pytest.fixture(scope="module")
def ref_and_frame():
    frame = from_kaggle(make_raw(4000, seed=3))
    return build_reference(frame, np.random.default_rng(0).uniform(0, 0.3, len(frame))), frame


def test_reference_bins_sum_to_one(ref_and_frame):
    ref, _ = ref_and_frame
    for spec in ref["fields"].values():
        assert sum(spec["expected"]) == pytest.approx(1.0, abs=1e-4)


def test_same_population_is_stable(ref_and_frame):
    ref, _ = ref_and_frame
    fresh = from_kaggle(make_raw(4000, seed=4))
    rep = drift_report(ref, fresh, None)
    assert rep["n_major"] == 0


def test_shifted_population_is_flagged(ref_and_frame):
    ref, frame = ref_and_frame
    shifted = frame.copy()
    shifted["income_total"] *= 1.6
    shifted["contract_type"] = "Revolving loans"
    rep = drift_report(ref, shifted, None)
    by = {r["field"]: r for r in rep["fields"]}
    assert by["income_total"]["status"] == "major"
    assert by["contract_type"]["status"] == "major"
    assert by["age_years"]["status"] == "stable"
    assert rep["fields"][0]["psi"] >= rep["fields"][-1]["psi"]


def test_missing_values_have_their_own_bin(ref_and_frame):
    ref, frame = ref_and_frame
    gone = frame.copy()
    gone["ext_source_3"] = np.nan                     # e.g. a bureau feed outage
    by = {r["field"]: r for r in drift_report(ref, gone, None)["fields"]}
    assert by["ext_source_3"]["status"] == "major"
    assert isinstance(pd.Series(by["ext_source_3"]["actual"]).iloc[-1], float)
