"""The browser demo must score exactly like the API: same trees, same TreeSHAP, same policy."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from credit_risk.contract import applicants_to_frame
from credit_risk.web_export import export, predict_raw, tree_shap

from .conftest import ROOT


@pytest.fixture(scope="module")
def web(model):
    return export(model)


def test_python_tree_walk_matches_lightgbm(web, model, samples):
    X = model.matrix(applicants_to_frame(samples)).to_numpy()
    assert np.max(np.abs(predict_raw(web, X) - model.booster.predict(X, raw_score=True))) < 1e-9


def test_python_treeshap_matches_lightgbm(web, model, samples):
    X = model.matrix(applicants_to_frame(samples[:15])).to_numpy()
    ours = np.array([tree_shap(web, x) for x in X])
    theirs = model.booster.predict(X, pred_contrib=True)
    assert np.max(np.abs(ours - theirs)) < 1e-9
    assert np.allclose(ours.sum(axis=1), model.booster.predict(X, raw_score=True))  # SHAP efficiency


def test_published_demo_model_is_the_production_model(model):
    published = json.loads((ROOT / "docs" / "assets" / "model.json").read_text())
    assert published["version"] == model.version
    assert published["features"] == model.features


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_scorer_matches_api(golden):
    out = subprocess.run(
        ["node", str(ROOT / "tests" / "js_parity.mjs"), str(ROOT / "docs" / "assets" / "model.json"),
         str(ROOT / "tests" / "data" / "golden.json")],
        capture_output=True, text=True, check=True,
    )
    js = json.loads(out.stdout)
    for j, case in zip(js, golden["cases"]):
        assert j["raw"] == pytest.approx(case["raw"], abs=1e-9)
        assert j["phi"] == pytest.approx(case["contributions"], abs=1e-9)
        assert j["decision"] == case["response"]["decision"]
        assert j["score"] == case["response"]["score"]
        assert j["reasons"] == [r["feature"] for r in case["response"]["reasons"]]
