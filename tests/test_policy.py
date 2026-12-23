import pytest

from credit_risk.config import load_params
from credit_risk.policy import Policy

POL = Policy.from_params(load_params()["policy"])


def test_break_even_cutoff():
    assert POL.decline_pd == pytest.approx(0.12 / 0.72)
    assert POL.expected_profit(POL.decline_pd, 1000) == pytest.approx(0.0, abs=1e-9)


def test_points_scale():
    assert POL.score(1 / 51) == 600          # 50:1 odds
    assert POL.score(1 / 101) == 620         # double the odds -> +20 points
    assert POL.score(0.01) > POL.score(0.10)


@pytest.mark.parametrize("p,decision", [(0.02, "approve"), (0.0999, "approve"), (0.10, "refer"),
                                        (0.16, "refer"), (0.17, "decline"), (0.9, "decline")])
def test_decision_bands(p, decision):
    assert POL.decide(p) == decision
