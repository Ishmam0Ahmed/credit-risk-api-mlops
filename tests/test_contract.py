import json

import numpy as np
import pytest
from pydantic import ValidationError

from credit_risk.contract import EXAMPLE, FIELDS, Applicant, applicants_to_frame, from_kaggle, to_records

from .conftest import DATA
from .synthetic import make_raw


def test_example_is_valid():
    assert Applicant.model_validate(EXAMPLE).credit_amount == 675000.0


@pytest.mark.parametrize("field,value", [
    ("age_years", 12), ("income_total", -5), ("ext_source_2", 1.4),
    ("region_rating", 0), ("contract_type", "Mortgage"), ("children", -1),
])
def test_out_of_contract_values_are_rejected(field, value):
    with pytest.raises(ValidationError):
        Applicant.model_validate({**EXAMPLE, field: value})


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        Applicant.model_validate({**EXAMPLE, "gender": "F"})


def test_real_kaggle_row_rejected_by_contract():
    # One row of Kaggle's application_test.csv has REGION_RATING_CLIENT_W_CITY = -1.
    bad = json.loads((DATA / "invalid_request.json").read_text())
    with pytest.raises(ValidationError) as e:
        Applicant.model_validate(bad)
    assert e.value.errors()[0]["loc"] == ("region_rating",)


def test_from_kaggle_units_and_sentinels():
    raw = make_raw(50, seed=1)
    raw.loc[0, "DAYS_EMPLOYED"] = 365243
    raw.loc[1, "DAYS_EMPLOYED"] = -730
    raw.loc[1, "DAYS_BIRTH"] = -3653
    out = from_kaggle(raw)
    assert list(out.columns) == FIELDS
    assert np.isnan(out.loc[0, "years_employed"])          # "not employed" code becomes null
    assert out.loc[1, "years_employed"] == pytest.approx(2.0, abs=0.01)
    assert out.loc[1, "age_years"] == pytest.approx(10.0, abs=0.01)


def test_records_round_trip_through_the_contract():
    recs = to_records(from_kaggle(make_raw(30, seed=2)))
    assert all(Applicant.model_validate(r) for r in recs)
    frame = applicants_to_frame(recs)
    assert frame.shape == (30, len(FIELDS))
