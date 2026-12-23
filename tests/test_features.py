import numpy as np
import pandas as pd

from credit_risk.contract import EXAMPLE, applicants_to_frame
from credit_risk.features import FEATURE_NAMES, build_features


def feats(**overrides):
    return build_features(applicants_to_frame([{**EXAMPLE, **overrides}])).iloc[0]


def test_columns_and_dtype():
    f = build_features(applicants_to_frame([EXAMPLE]))
    assert list(f.columns) == FEATURE_NAMES
    assert all(f.dtypes == "float64")


def test_no_protected_attribute_is_a_feature():
    assert not any("gender" in f or "sex" in f for f in FEATURE_NAMES)


def test_ratios():
    f = feats(credit_amount=500000, income_total=100000, annuity=25000)
    assert f["credit_to_income"] == 5.0
    assert f["credit_term"] == 20.0
    assert f["annuity_to_income"] == 0.25


def test_missing_values_propagate_instead_of_crashing():
    f = feats(annuity=None, years_employed=None, ext_source_1=None, ext_source_2=None, ext_source_3=None)
    assert np.isnan(f["credit_term"]) and np.isnan(f["annuity_to_income"])
    assert f["not_employed"] == 1.0 and np.isnan(f["employed_share_of_life"])
    assert f["ext_missing"] == 3 and np.isnan(f["ext_mean"]) and np.isnan(f["ext_weighted"])


def test_bureau_score_summaries():
    f = feats(ext_source_1=None, ext_source_2=0.2, ext_source_3=0.6)
    assert f["ext_mean"] == 0.4
    assert f["ext_min"] == 0.2
    assert f["ext_weighted"] == (0.2 * 3 + 0.6 * 4) / 7
    assert f["ext_missing"] == 1


def test_categories_use_fixed_codes():
    assert feats(contract_type="Cash loans")["contract_type"] == 0
    assert feats(contract_type="Revolving loans")["contract_type"] == 1
    assert np.isnan(feats(occupation=None)["occupation"])


def test_one_row_equals_the_same_row_inside_a_batch(samples):
    batch = build_features(applicants_to_frame(samples[:50]))
    for i in (0, 17, 49):
        single = build_features(applicants_to_frame([samples[i]])).iloc[0]
        pd.testing.assert_series_equal(single, batch.iloc[i], check_names=False)
