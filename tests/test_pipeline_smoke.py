"""The whole pipeline (split, train, gate, register, promote, drift) on synthetic data."""

import json

from credit_risk.model import ModelVersion
from credit_risk.registry import Registry
from credit_risk.train import run

from .synthetic import make_raw


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("CREDIT_RISK_NO_MLFLOW", "1")
    data = tmp_path / "data"
    data.mkdir()
    make_raw(6000, seed=11).to_parquet(data / "application_train_subset.parquet")
    make_raw(1500, seed=12, with_target=False).to_parquet(data / "application_test_subset.parquet")
    reg = Registry(tmp_path / "models")

    report = run(registry=reg, data_dir=data, reports_dir=tmp_path / "reports", latency_requests=50)

    assert report["metrics"]["auc"] > 0.6
    assert report["parity_max_abs_diff"] < 1e-9 and report["train_serve_skew"] < 1e-9
    vdir = reg.version_dir("v1")
    for f in ("model.txt", "metadata.json", "reference.json", "gate.json"):
        assert (vdir / f).exists()
    meta = json.loads((vdir / "metadata.json").read_text())
    assert "CODE_GENDER" not in meta["features"]
    assert ModelVersion.load(vdir).version == "v1"
    assert (tmp_path / "reports" / "train_v1.json").exists()
    # synthetic data is weaker than the real thing, so the AUC floor decides promotion
    assert reg.read()["versions"]["v1"]["gate_passed"] == report["gate"]["passed"]
