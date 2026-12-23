import pytest

from credit_risk.config import load_params
from credit_risk.gate import run_gate
from credit_risk.registry import Registry

GATE = load_params()["gate"]
GOOD = {"auc": 0.77, "ece": 0.003}
FAIR = {"auc_gap": 0.002, "approval_ratio": 0.92}


def test_gate_passes_a_good_model():
    g = run_gate(GATE, GOOD, FAIR, 0.0, 5.0, None)
    assert g["passed"] and len(g["checks"]) == 6


@pytest.mark.parametrize("metrics,fair,parity,p95,failing", [
    ({"auc": 0.71, "ece": 0.003}, FAIR, 0.0, 5.0, "hold-out AUC"),
    ({"auc": 0.77, "ece": 0.05}, FAIR, 0.0, 5.0, "calibration (ECE)"),
    (GOOD, {"auc_gap": 0.05, "approval_ratio": 0.92}, 0.0, 5.0, "gender AUC gap"),
    (GOOD, {"auc_gap": 0.0, "approval_ratio": 0.7}, 0.0, 5.0, "approval-rate ratio"),
    (GOOD, FAIR, 1e-3, 5.0, "export parity"),
    (GOOD, FAIR, 0.0, 80.0, "p95 latency (ms)"),
])
def test_gate_blocks_each_failure(metrics, fair, parity, p95, failing):
    g = run_gate(GATE, metrics, fair, parity, p95, None)
    assert not g["passed"]
    assert [c["check"] for c in g["checks"] if not c["passed"]] == [failing]


def test_challenger_must_not_be_worse_than_production():
    g = run_gate(GATE, {"auc": 0.762, "ece": 0.003}, FAIR, 0.0, 5.0, {"auc": 0.770})
    assert not g["passed"]


def test_register_promote_reject_and_roll_back(tmp_path):
    reg = Registry(tmp_path)
    assert reg.next_version() == "v1"
    reg.register("v1", {"metrics": GOOD}, passed=True)
    reg.promote("v1")
    reg.register("v2", {"metrics": {"auc": 0.70}}, passed=False)
    with pytest.raises(PermissionError):
        reg.promote("v2")                              # failed the gate
    reg.register("v3", {"metrics": GOOD}, passed=True)
    reg.promote("v3")
    assert reg.production() == "v3"
    assert reg.read()["versions"]["v1"]["status"] == "archived"
    reg.promote("v1")                                  # roll back
    assert reg.production() == "v1"
    assert [h["production"] for h in reg.read()["history"]] == ["v1", "v3", "v1"]
