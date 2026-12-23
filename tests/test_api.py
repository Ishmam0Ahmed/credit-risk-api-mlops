import json

from credit_risk.contract import EXAMPLE

from .conftest import DATA


def test_health_and_readiness(client, model):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready").json()
    assert r == {"status": "ready", "model_version": model.version}


def test_model_card_endpoint(client, model):
    body = client.get("/v1/model").json()
    assert body["version"] == model.version
    assert body["metrics"]["auc"] > 0.75
    assert len(body["features"]) == len(model.features)


def test_score_one_applicant(client, model):
    r = client.post("/v1/score", json=EXAMPLE, headers={"x-request-id": "abc123"})
    assert r.status_code == 200
    body = r.json()
    assert r.headers["x-request-id"] == "abc123" and body["request_id"] == "abc123"
    assert r.headers["x-model-version"] == model.version
    assert 0 < body["probability_of_default"] < 1
    assert body["decision"] in {"approve", "refer", "decline"}
    assert body["risk_band"] in set("ABCDEF")
    assert 300 < body["score"] < 900
    assert "reasons" not in body


def test_explain_returns_reason_codes(client):
    body = client.post("/v1/score?explain=true", json=EXAMPLE).json()
    assert 1 <= len(body["reasons"]) <= 4
    assert {r["effect"] for r in body["reasons"]} <= {"raises risk", "lowers risk"}
    mags = [abs(r["log_odds"]) for r in body["reasons"]]
    assert mags == sorted(mags, reverse=True)


def test_contract_violation_is_a_422_not_a_score(client):
    bad = json.loads((DATA / "invalid_request.json").read_text())
    r = client.post("/v1/score", json=bad)
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "request does not match the data contract"
    assert body["details"][0]["field"] == "region_rating"
    assert "credit_risk_validation_errors_total 1" in client.get("/metrics").text


def test_missing_required_field(client):
    body = {k: v for k, v in EXAMPLE.items() if k != "income_total"}
    r = client.post("/v1/score", json=body)
    assert r.status_code == 422 and r.json()["details"][0]["field"] == "income_total"


def test_batch_matches_single_requests(client, samples):
    batch = client.post("/v1/score/batch", json={"applicants": samples[:25]}).json()["results"]
    for i in (0, 12, 24):
        single = client.post("/v1/score", json=samples[i]).json()
        assert single["probability_of_default"] == batch[i]["probability_of_default"]
        assert single["decision"] == batch[i]["decision"]


def test_batch_size_limit(client, samples):
    r = client.post("/v1/score/batch", json={"applicants": (samples * 3)[:1001]})
    assert r.status_code == 422


def test_api_key(prod_dir, monkeypatch):
    from fastapi.testclient import TestClient

    from credit_risk.api.app import create_app

    monkeypatch.setenv("CREDIT_RISK_API_KEY", "s3cret")
    with TestClient(create_app(prod_dir)) as c:
        assert c.post("/v1/score", json=EXAMPLE).status_code == 401
        assert c.post("/v1/score", json=EXAMPLE, headers={"x-api-key": "s3cret"}).status_code == 200
        assert c.get("/health").status_code == 200        # probes stay open


def test_live_drift_needs_traffic_then_reports(client, samples):
    assert client.get("/v1/monitoring/drift").json()["overall"] == "not enough traffic"
    client.post("/v1/score/batch", json={"applicants": samples[:300]})
    rep = client.get("/v1/monitoring/drift").json()
    assert rep["n"] == 300
    assert {r["field"] for r in rep["fields"]} >= {"income_total", "probability_of_default"}


def test_prometheus_metrics(client):
    client.post("/v1/score", json=EXAMPLE)
    text = client.get("/metrics").text
    assert 'credit_risk_requests_total{endpoint="/v1/score",status="200"} 1' in text
    assert "credit_risk_score_latency_seconds_bucket" in text
    assert "credit_risk_model_info" in text
