"""Training pipeline: data -> features -> LightGBM -> evaluation -> quality gate -> registry.

    credit-risk train                 # train, gate, register (and promote if the gate passes)
    credit-risk train --baselines     # also score the comparison models for the README
    credit-risk train --exclude-bureau --name no-bureau   # a deliberately weaker challenger
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from . import __version__
from .config import REPORTS_DIR, ROOT, load_params
from .contract import from_kaggle, validate_frame
from .data import load_raw, make_splits
from .drift import build_reference, drift_report
from .evaluate import calibration_table, decile_table, metrics
from .fairness import audit
from .features import CATEGORICAL_FEATURES, FEATURE_NAMES, build_features
from .gate import run_gate
from .model import ModelVersion
from .policy import Policy
from .registry import Registry
from .web_export import export, predict_raw

BUREAU = ["ext_source_1", "ext_source_2", "ext_source_3", "ext_mean", "ext_min", "ext_weighted", "ext_missing"]


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def fit_lgbm(cfg: dict, X_tr, y_tr, X_va, y_va, features: list[str], seed: int) -> lgb.Booster:
    params = {k: v for k, v in cfg.items() if k not in ("num_boost_round", "early_stopping_rounds", "exclude_features")}
    params.update(verbose=-1, seed=seed, deterministic=True, force_row_wise=True, num_threads=0)
    cats = [f for f in CATEGORICAL_FEATURES if f in features]
    dtr = lgb.Dataset(X_tr[features], y_tr, categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(X_va[features], y_va, categorical_feature=cats, reference=dtr)
    return lgb.train(params, dtr, cfg["num_boost_round"], valid_sets=[dva],
                     callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False)])


def policy_outcomes(y, p, amount, policy: Policy) -> dict:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "amt": np.asarray(amount)})
    df["decision"] = [policy.decide(x) for x in df["p"]]
    profit = np.where(df["y"] == 1, -policy.lgd, policy.margin) * df["amt"]
    rows = []
    for d in ("approve", "refer", "decline"):
        g = df[df["decision"] == d]
        rows.append({"decision": d, "share": round(len(g) / len(df), 4),
                     "default_rate": round(float(g["y"].mean()), 4) if len(g) else None})
    lend = df["decision"] != "decline"   # refer is assumed approved after review (upper bound)
    return {
        "bands": rows,
        "base_default_rate": round(float(df["y"].mean()), 4),
        "default_rate_if_not_declined": round(float(df.loc[lend, "y"].mean()), 4),
        "share_of_defaults_declined": round(float((~lend & (df["y"] == 1)).sum() / (df["y"] == 1).sum()), 4),
        "profit_approve_all": round(float(profit.sum()), 0),
        "profit_policy": round(float(profit[lend].sum()), 0),
    }


def measure_latency(version_dir: Path, sample: list[dict], n: int = 600) -> dict:
    import logging

    from fastapi.testclient import TestClient

    from .api.app import create_app

    root = logging.getLogger()
    old_level = root.level
    root.setLevel(logging.WARNING)   # keep request logs out of the benchmark output
    try:
        return _benchmark(TestClient, create_app, version_dir, sample, n)
    finally:
        root.setLevel(old_level)


def _benchmark(TestClient, create_app, version_dir: Path, sample: list[dict], n: int) -> dict:
    with TestClient(create_app(version_dir)) as client:
        for rec in sample[:30]:                      # warm-up
            client.post("/v1/score", json=rec)
        times = []
        for i in range(n):
            t = time.perf_counter()
            r = client.post("/v1/score", json=sample[i % len(sample)])
            times.append(time.perf_counter() - t)
            assert r.status_code == 200, r.text
        t = time.perf_counter()
        r = client.post("/v1/score/batch", json={"applicants": (sample * 10)[:1000]})
        batch_s = time.perf_counter() - t
        assert r.status_code == 200
        t = time.perf_counter()
        for rec in sample[:200]:
            client.post("/v1/score?explain=true", json=rec)
        explain_ms = (time.perf_counter() - t) / 200 * 1000
    ms = np.array(times) * 1000
    return {
        "n_requests": n, "p50_ms": round(float(np.percentile(ms, 50)), 2),
        "p95_ms": round(float(np.percentile(ms, 95)), 2), "p99_ms": round(float(np.percentile(ms, 99)), 2),
        "explain_mean_ms": round(explain_ms, 2),
        "batch_1000_ms": round(batch_s * 1000, 1),
        "batch_rows_per_second": round(1000 / batch_s),
        "histogram_ms": np.histogram(ms, bins=np.arange(0, max(30, np.ceil(ms.max()) + 1), 0.5))[0].tolist(),
        "where": f"in-process TestClient, {platform.processor() or platform.machine()}, 1 worker",
    }


def baselines(cfg: dict, splits, seed: int) -> list[dict]:
    """Comparison models scored on the same hold-out set."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    Xtr, Xva, Xte = (build_features(f) for f in (splits.train, splits.valid, splits.test))
    out = []
    ext = Xte["ext_mean"].fillna(Xte["ext_mean"].mean())
    out.append({"model": "Average bureau score, no training", **metrics(splits.y_test, 1 - ext)})

    num = [f for f in FEATURE_NAMES if f not in CATEGORICAL_FEATURES]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL_FEATURES),
    ])
    lr = make_pipeline(pre, LogisticRegression(max_iter=2000, C=0.5))
    lr.fit(Xtr.clip(-1e7, 1e7), splits.y_train)
    out.append({"model": "Logistic regression, same 37 features",
                **metrics(splits.y_test, lr.predict_proba(Xte.clip(-1e7, 1e7))[:, 1])})

    no_bureau = [f for f in FEATURE_NAMES if f not in BUREAU]
    b = fit_lgbm(cfg, Xtr, splits.y_train, Xva, splits.y_valid, no_bureau, seed)
    out.append({"model": "LightGBM without the 3 bureau scores", **metrics(splits.y_test, b.predict(Xte[no_bureau]))})

    # What the narrow API contract costs: add 4 more application columns the API does not ask for.
    raw, _ = load_raw(load_params()["data"]["dir"])
    extra_cols = ["ORGANIZATION_TYPE", "DEF_30_CNT_SOCIAL_CIRCLE", "OBS_30_CNT_SOCIAL_CIRCLE", "FLAG_DOCUMENT_3"]

    def with_extra(X):
        e = raw.loc[X.index, extra_cols].copy()
        e["ORGANIZATION_TYPE"] = e["ORGANIZATION_TYPE"].cat.codes.astype("float64")
        return pd.concat([X, e.astype("float64")], axis=1)

    Xtr2, Xva2, Xte2 = with_extra(Xtr), with_extra(Xva), with_extra(Xte)
    feats2 = FEATURE_NAMES + extra_cols
    params2 = dict(cfg)
    dtr = lgb.Dataset(Xtr2[feats2], splits.y_train, categorical_feature=CATEGORICAL_FEATURES + ["ORGANIZATION_TYPE"])
    dva = lgb.Dataset(Xva2[feats2], splits.y_valid, reference=dtr)
    p = {k: v for k, v in params2.items() if k not in ("num_boost_round", "early_stopping_rounds", "exclude_features")}
    p.update(verbose=-1, seed=seed, deterministic=True, force_row_wise=True)
    m2 = lgb.train(p, dtr, cfg["num_boost_round"], valid_sets=[dva],
                   callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False)])
    out.append({"model": "LightGBM + 4 application columns the API leaves out",
                **metrics(splits.y_test, m2.predict(Xte2[feats2]))})
    return out


def _mlflow_log(params: dict, version: str, summary: dict, version_dir: Path) -> str | None:
    import os

    if os.environ.get("CREDIT_RISK_NO_MLFLOW"):
        return None
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
    except ImportError:
        return None
    try:
        return _mlflow_run(mlflow, params, version, summary, version_dir)
    except Exception as e:  # tracking must never break training
        print(f"    (MLflow tracking skipped: {type(e).__name__}: {str(e)[:120]})")
        return None


def _mlflow_run(mlflow, params, version, summary, version_dir) -> str:
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    if mlflow.get_experiment_by_name("credit-risk-api") is None:
        mlflow.create_experiment("credit-risk-api", artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment("credit-risk-api")
    with mlflow.start_run(run_name=version) as run:
        flat = {f"model.{k}": v for k, v in params["model"].items() if k != "exclude_features"}
        flat.update({f"policy.{k}": v for k, v in params["policy"].items() if k != "score"})
        flat["model.exclude_features"] = ",".join(params["model"]["exclude_features"]) or "none"
        mlflow.log_params(flat)
        mlflow.log_metrics({f"test_{k}": v for k, v in summary["metrics"].items()})
        mlflow.log_metric("gate_passed", int(summary["gate_passed"]))
        mlflow.set_tags({"version": version, "data_md5": summary["data_md5"]})
        for f in ("metadata.json", "gate.json", "model.txt"):
            mlflow.log_artifact(str(version_dir / f))
        return run.info.run_id


def run(name: str | None = None, exclude: list[str] | None = None, with_baselines: bool = False,
        promote: bool = True, registry: Registry | None = None, data_dir: str | Path | None = None,
        reports_dir: str | Path | None = None, latency_requests: int = 600) -> dict:
    t0 = time.time()
    params = load_params()
    if exclude:
        params["model"]["exclude_features"] = exclude
    if data_dir:
        params["data"]["dir"] = str(data_dir)
    reports = Path(reports_dir) if reports_dir else REPORTS_DIR
    dcfg, mcfg = params["data"], params["model"]
    policy = Policy.from_params(params["policy"])
    registry = registry or Registry()

    print("1/7 load + split", flush=True)
    s = make_splits(dcfg["dir"], dcfg["valid_size"], dcfg["test_size"], dcfg["seed"])
    features = [f for f in FEATURE_NAMES if f not in mcfg["exclude_features"]]
    Xtr, Xva, Xte = (build_features(f) for f in (s.train, s.valid, s.test))

    print("2/7 train LightGBM", flush=True)
    booster = fit_lgbm(mcfg, Xtr, s.y_train, Xva, s.y_valid, features, dcfg["seed"])
    p_te = booster.predict(Xte[features], num_iteration=booster.best_iteration)
    p_tr = booster.predict(Xtr[features], num_iteration=booster.best_iteration)
    m = metrics(s.y_test, p_te)
    print(f"    trees={booster.best_iteration}  test AUC={m['auc']}  ECE={m['ece']}", flush=True)

    print("3/7 policy, fairness, drift reference", flush=True)
    fair = audit(s.y_test, p_te, s.gender_test, policy)
    outcomes = policy_outcomes(s.y_test, p_te, s.test["credit_amount"], policy)
    reference = build_reference(s.train, p_tr, params["drift"]["bins"])

    version = registry.next_version()
    vdir = registry.version_dir(version)
    vdir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(vdir / "model.txt"), num_iteration=booster.best_iteration)
    importance = booster.feature_importance("gain", iteration=booster.best_iteration)
    meta = {
        "version": version,
        "name": name or ("challenger" if exclude else "contract-model"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "LightGBM gradient-boosted trees (binary log-loss)",
        "n_trees": int(booster.best_iteration),
        "features": features,
        "categorical_features": [f for f in CATEGORICAL_FEATURES if f in features],
        "metrics": m,
        "policy": policy.as_dict(),
        "data": {
            "source": "Kaggle Home Credit Default Risk, application_train.csv",
            "md5": s.data_md5, "n_train": len(s.train), "n_valid": len(s.valid), "n_test": len(s.test),
            "default_rate": round(float(s.y_test.mean()), 4),
        },
        "params": mcfg,
        "importance_gain": {f: round(float(v), 1) for f, v in sorted(zip(features, importance), key=lambda t: -t[1])},
        "libraries": {"credit_risk": __version__, "lightgbm": lgb.__version__, "scikit-learn": sklearn.__version__,
                      "pandas": pd.__version__, "python": platform.python_version()},
        "git_sha": _git_sha(),
    }
    (vdir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (vdir / "reference.json").write_text(json.dumps(reference) + "\n")

    print("4/7 export + parity check", flush=True)
    mv = ModelVersion.load(vdir)
    web = export(mv)
    sample_X = mv.matrix(s.test.iloc[:2000])
    parity = float(np.max(np.abs(predict_raw(web, sample_X.to_numpy()) - mv.booster.predict(sample_X, raw_score=True))))
    # serving path == training path: same rows through the API code give the training predictions
    api_pd = mv.score_frame(s.test.iloc[:2000]).pd
    skew = float(np.max(np.abs(api_pd - p_te[:2000])))
    print(f"    parity max|diff|={parity:.2e}  train/serve skew={skew:.2e}", flush=True)

    print("5/7 latency through the API", flush=True)
    from .contract import to_records
    lat = measure_latency(vdir, to_records(s.test.iloc[:300]), latency_requests)
    print(f"    p50={lat['p50_ms']}ms p95={lat['p95_ms']}ms batch={lat['batch_rows_per_second']} rows/s", flush=True)

    print("6/7 quality gate", flush=True)
    prod = registry.production()
    prod_metrics = registry.read()["versions"][prod]["metrics"] if prod else None
    gate = run_gate(params["gate"], m, fair, max(parity, skew), lat["p95_ms"], prod_metrics)
    gate.update(version=version, compared_with=prod)
    (vdir / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    summary = {"name": meta["name"], "metrics": m, "n_trees": meta["n_trees"], "data_md5": s.data_md5,
               "n_features": len(features)}
    registry.register(version, summary, gate["passed"])
    run_id = _mlflow_log(params, version, {**summary, "gate_passed": gate["passed"]}, vdir)
    if gate["passed"] and promote:
        registry.promote(version)
    for c in gate["checks"]:
        print(f"    [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['value']} (limit {c['threshold']})")
    print(f"    -> {version} {'PROMOTED to production' if gate['passed'] and promote else 'not promoted'}")

    print("7/7 reports", flush=True)
    reports.mkdir(parents=True, exist_ok=True)
    report = {
        "version": version, "name": meta["name"], "metrics": m, "n_trees": meta["n_trees"],
        "calibration": calibration_table(s.y_test, p_te), "deciles": decile_table(s.y_test, p_te),
        "policy": policy.as_dict(), "policy_outcomes": outcomes, "fairness": fair,
        "latency": lat, "parity_max_abs_diff": parity, "train_serve_skew": skew,
        "gate": gate, "importance_gain": meta["importance_gain"], "mlflow_run_id": run_id,
        "data": meta["data"], "seconds": round(time.time() - t0, 1),
    }
    if with_baselines:
        print("    baselines...", flush=True)
        this = {"model": "This model (API contract, 37 features)", **m}
        report["baselines"] = baselines(mcfg, s, dcfg["seed"]) + [this]
    (reports / f"train_{version}.json").write_text(json.dumps(report, indent=2) + "\n")
    if gate["passed"] and promote:
        drift_kaggle(vdir, params["data"]["dir"], reports)
    print(f"done in {time.time() - t0:.0f}s")
    return report


def drift_kaggle(vdir: Path, data_dir: str | Path | None = None, reports_dir: str | Path | None = None) -> dict:
    """Score Kaggle's unlabelled test applicants as if they were the first weeks of live traffic."""
    params = load_params()
    raw, _ = load_raw(data_dir or params["data"]["dir"], "application_test")
    fields = from_kaggle(raw)
    ok, errors = validate_frame(fields)
    mv = ModelVersion.load(vdir)
    reference = json.loads((vdir / "reference.json").read_text())
    live = fields[ok]
    pds = mv.score_frame(live).pd
    rep = drift_report(reference, live, pds, params["drift"]["moderate"], params["drift"]["major"])
    rep["model_version"] = mv.version
    rep["source"] = "Kaggle application_test.csv (48,744 unlabelled applicants)"
    rep["contract_rejections"] = {"n": int((~ok).sum()), "examples": errors[:5]}
    rep["mean_pd"] = round(float(pds.mean()), 4)
    rep["decision_mix"] = {d: round(float(np.mean([mv.policy.decide(p) == d for p in pds])), 4)
                           for d in ("approve", "refer", "decline")}
    out = Path(reports_dir) if reports_dir else REPORTS_DIR
    (out / "drift_kaggle_test.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"    drift on Kaggle test applicants: overall={rep['overall']}, "
          f"major={rep['n_major']}, moderate={rep['n_moderate']}, rejected={rep['contract_rejections']['n']}")
    return rep
