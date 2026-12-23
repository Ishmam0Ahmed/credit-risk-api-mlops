"""Export a model version to compact JSON so the static demo can score in the browser.

The JSON holds every tree (split feature, threshold or category set, missing-value routing, leaf
values and node counts). ``web/scorer.js`` walks these trees and computes TreeSHAP reason codes.
:func:`predict_raw` and :func:`tree_shap` below are a pure-Python reference of the same algorithms;
tests check both the Python reference and the JavaScript port against LightGBM itself.
"""

from __future__ import annotations

import math

import numpy as np

from .contract import CATEGORIES
from .features import EXT_WEIGHTS, FEATURE_LABELS, FEATURE_SOURCES
from .model import ModelVersion

K_ZERO = 1e-35


def _flatten(node: dict, out: dict) -> int:
    i = len(out["f"])
    for k in out:
        out[k].append(None)
    if "leaf_index" in node:
        out["f"][i] = -1
        out["v"][i] = node["leaf_value"]
        out["c"][i] = node["leaf_count"]
        return i
    out["f"][i] = node["split_feature"]
    out["v"][i] = node["internal_value"]
    out["c"][i] = node["internal_count"]
    out["d"][i] = 1 if node["default_left"] else 0
    out["m"][i] = {"None": 0, "Zero": 1, "NaN": 2}[node["missing_type"]]
    if node["decision_type"] == "==":
        out["t"][i] = [int(x) for x in str(node["threshold"]).split("||")]
    else:
        out["t"][i] = float(node["threshold"])
    out["l"][i] = _flatten(node["left_child"], out)
    out["r"][i] = _flatten(node["right_child"], out)
    return i


def export(model: ModelVersion) -> dict:
    dump = model.booster.dump_model()
    trees = []
    for info in dump["tree_info"]:
        out = {k: [] for k in ("f", "t", "d", "m", "l", "r", "v", "c")}
        _flatten(info["tree_structure"], out)
        trees.append(out)
    return {
        "version": model.version,
        "features": model.features,
        "labels": {f: FEATURE_LABELS.get(f, f) for f in model.features},
        "sources": {f: FEATURE_SOURCES.get(f, [f]) for f in model.features},
        "categories": {k: list(v) for k, v in CATEGORIES.items()},
        "ext_weights": list(EXT_WEIGHTS),
        "policy": model.policy.as_dict(),
        "trees": trees,
    }


def _next(tree: dict, i: int, x: np.ndarray) -> int:
    fval = x[tree["f"][i]]
    thr, mt = tree["t"][i], tree["m"][i]
    if isinstance(thr, list):  # categorical split
        if math.isnan(fval) or int(fval) < 0:
            return tree["r"][i]
        return tree["l"][i] if int(fval) in thr else tree["r"][i]
    if math.isnan(fval) and mt != 2:
        fval = 0.0
    if (mt == 1 and -K_ZERO <= fval <= K_ZERO) or (mt == 2 and math.isnan(fval)):
        return tree["l"][i] if tree["d"][i] else tree["r"][i]
    return tree["l"][i] if fval <= thr else tree["r"][i]


def predict_raw(web: dict, X: np.ndarray) -> np.ndarray:
    out = np.zeros(len(X))
    for r, x in enumerate(np.asarray(X, dtype="float64")):
        s = 0.0
        for tree in web["trees"]:
            i = 0
            while tree["f"][i] != -1:
                i = _next(tree, i, x)
            s += tree["v"][i]
        out[r] = s
    return out


def tree_shap(web: dict, x: np.ndarray) -> np.ndarray:
    """Exact TreeSHAP (Lundberg et al. 2018, Algorithm 2) with node counts as cover.

    Returns len(features) + 1 values; the last one is the expected value (bias).
    """
    x = np.asarray(x, dtype="float64")
    n_feat = len(web["features"])
    phi = np.zeros(n_feat + 1)

    def extend(m, pz, po, pi):
        m = [list(e) for e in m]
        L = len(m)
        m.append([pi, pz, po, 1.0 if L == 0 else 0.0])
        for i in range(L - 1, -1, -1):
            m[i + 1][3] += po * m[i][3] * (i + 1) / (L + 1)
            m[i][3] = pz * m[i][3] * (L - i) / (L + 1)
        return m

    def unwind(m, i):
        m = [list(e) for e in m]
        L = len(m) - 1
        n = m[L][3]
        _, z, o, _ = m[i]
        for j in range(L - 1, -1, -1):
            if o != 0:
                t = m[j][3]
                m[j][3] = n * (L + 1) / ((j + 1) * o)
                n = t - m[j][3] * z * (L - j) / (L + 1)
            else:
                m[j][3] = m[j][3] * (L + 1) / (z * (L - j))
        for j in range(i, L):
            m[j][0], m[j][1], m[j][2] = m[j + 1][0], m[j + 1][1], m[j + 1][2]
        return m[:L]

    def unwound_sum(m, i):
        L = len(m) - 1
        _, z, o, _ = m[i]
        total, n = 0.0, m[L][3]
        for j in range(L - 1, -1, -1):
            if o != 0:
                w = n * (L + 1) / ((j + 1) * o)
                total += w
                n = m[j][3] - w * z * (L - j) / (L + 1)
            else:
                total += m[j][3] * (L + 1) / (z * (L - j))
        return total

    def recurse(tree, j, m, pz, po, pi):
        m = extend(m, pz, po, pi)
        if tree["f"][j] == -1:
            for i in range(1, len(m)):
                w = unwound_sum(m, i)
                phi[m[i][0]] += w * (m[i][2] - m[i][1]) * tree["v"][j]
            return
        hot = _next(tree, j, x)
        cold = tree["r"][j] if hot == tree["l"][j] else tree["l"][j]
        d = tree["f"][j]
        iz = io = 1.0
        for k in range(1, len(m)):
            if m[k][0] == d:
                iz, io = m[k][1], m[k][2]
                m = unwind(m, k)
                break
        cj = tree["c"][j]
        recurse(tree, hot, m, iz * tree["c"][hot] / cj, io, d)
        recurse(tree, cold, m, iz * tree["c"][cold] / cj, 0.0, d)

    for tree in web["trees"]:
        phi[n_feat] += expected_value(tree)
        if tree["f"][0] == -1:
            continue
        recurse(tree, 0, [], 1.0, 1.0, -1)
    return phi


def expected_value(tree: dict) -> float:
    """Count-weighted mean leaf value (LightGBM's Tree::ExpectedValue)."""
    if tree["f"][0] == -1:
        return tree["v"][0]
    total = tree["c"][0]
    return sum(c / total * v for f, c, v in zip(tree["f"], tree["c"], tree["v"]) if f == -1)
