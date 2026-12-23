"""Quality gate: the checks a new model must pass before it can serve traffic."""

from __future__ import annotations


def _check(name: str, value, threshold, ok: bool, rule: str) -> dict:
    return {"check": name, "value": value, "threshold": threshold, "passed": bool(ok), "rule": rule}


def run_gate(cfg: dict, metrics: dict, fairness: dict, parity_error: float, p95_ms: float,
             production_metrics: dict | None) -> dict:
    checks = [
        _check("hold-out AUC", metrics["auc"], cfg["min_auc"], metrics["auc"] >= cfg["min_auc"],
               "AUC on the untouched 15% hold-out must reach the floor"),
        _check("calibration (ECE)", metrics["ece"], cfg["max_ece"], metrics["ece"] <= cfg["max_ece"],
               "predicted PDs must match observed default rates; decisions use PD cut-offs"),
        _check("gender AUC gap", fairness["auc_gap"], cfg["max_gender_auc_gap"],
               fairness["auc_gap"] <= cfg["max_gender_auc_gap"],
               "the model must rank risk about equally well for women and men"),
        _check("approval-rate ratio", fairness["approval_ratio"], cfg["min_approval_ratio"],
               fairness["approval_ratio"] >= cfg["min_approval_ratio"],
               "four-fifths rule: lower approval rate / higher approval rate"),
        _check("export parity", parity_error, cfg["max_parity_error"],
               parity_error <= cfg["max_parity_error"],
               "the JSON export must reproduce the booster's raw scores (max abs difference)"),
        _check("p95 latency (ms)", p95_ms, cfg["max_p95_latency_ms"], p95_ms <= cfg["max_p95_latency_ms"],
               "single /v1/score request through validation, features, model and policy"),
    ]
    if production_metrics is not None:
        floor = round(production_metrics["auc"] - cfg["max_auc_drop_vs_production"], 4)
        checks.append(_check("AUC vs production", metrics["auc"], floor, metrics["auc"] >= floor,
                             "a challenger may not be worse than the current production model"))
    return {"passed": all(c["passed"] for c in checks), "checks": checks}
