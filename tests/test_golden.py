"""Train/serve-skew guard: the committed model must reproduce the committed golden outputs."""

import pytest

from credit_risk.contract import applicants_to_frame


def test_golden_file_matches_production_version(golden, model):
    assert golden["model_version"] == model.version


def test_probabilities_unchanged(golden, model):
    frame = applicants_to_frame([c["request"] for c in golden["cases"]])
    scored = model.score_frame(frame, explain=True)
    for i, case in enumerate(golden["cases"]):
        assert scored.raw[i] == pytest.approx(case["raw"], abs=1e-9)
        assert scored.contributions[i] == pytest.approx(case["contributions"], abs=1e-9)


def test_api_responses_unchanged(golden, client):
    for case in golden["cases"][:20]:
        body = client.post("/v1/score?explain=true", json=case["request"]).json()
        for key in ("probability_of_default", "score", "decision", "risk_band"):
            assert body[key] == case["response"][key]
        assert [r["feature"] for r in body["reasons"]] == [r["feature"] for r in case["response"]["reasons"]]
