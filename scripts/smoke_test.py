"""Smoke-test a running API (used by CI against the Docker container).

    python scripts/smoke_test.py http://localhost:8000
"""

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:8000"
DATA = Path(__file__).resolve().parents[1] / "tests" / "data"


def call(path, body=None):
    req = urllib.request.Request(BASE + path, method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"null") if "json" in r.headers.get("content-type", "") \
                else r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


for _ in range(30):                       # wait for the container to load the model
    try:
        if call("/ready")[0] == 200:
            break
    except Exception:
        pass
    time.sleep(1)
else:
    sys.exit("API never became ready")

golden = json.loads((DATA / "golden.json").read_text())
case = golden["cases"][0]
status, body = call("/v1/score?explain=true", case["request"])
assert status == 200, body
assert body["probability_of_default"] == case["response"]["probability_of_default"], body
assert body["decision"] == case["response"]["decision"]
print("score:", json.dumps({k: body[k] for k in ("model_version", "probability_of_default", "score", "decision")}))

status, body = call("/v1/score", json.loads((DATA / "invalid_request.json").read_text()))
assert status == 422, body
print("contract violation ->", status, body["details"][0])

status, body = call("/v1/score/batch", {"applicants": [c["request"] for c in golden["cases"]]})
assert status == 200 and len(body["results"]) == len(golden["cases"])
print(f"batch of {len(body['results'])}: ok")
status, text = call("/metrics")
assert "credit_risk_requests_total" in text
print("metrics: ok\nSMOKE TEST PASSED")
