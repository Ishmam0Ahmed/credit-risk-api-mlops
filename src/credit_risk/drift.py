"""Data and prediction drift with the Population Stability Index (PSI).

At training time :func:`build_reference` stores, for every contract field and for the model's
predicted PD, the training distribution over fixed bins (deciles for numbers, one bin per
category, plus a bin for missing). At serving time the same bins are filled with live traffic and
compared with :func:`psi`. Rule of thumb used by credit-risk teams:

* PSI < 0.10  stable
* 0.10 - 0.25 moderate shift: investigate
* PSI > 0.25  major shift: retrain or roll back
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .contract import BOOL_FIELDS, CATEGORIES, FIELDS

EPS = 1e-4
PD_FIELD = "probability_of_default"


def _numeric_edges(values: np.ndarray, bins: int) -> list[float]:
    v = values[~np.isnan(values)]
    if len(v) == 0:
        return []
    qs = np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1])
    return [float(x) for x in np.unique(np.round(qs, 8))]


def _bin_numeric(values: np.ndarray, edges: list[float]) -> np.ndarray:
    """Counts per bin: len(edges)+1 value bins (x <= e0, e0 < x <= e1, ...) then a missing bin."""
    values = np.asarray(values, dtype="float64")
    miss = np.isnan(values)
    idx = np.searchsorted(np.asarray(edges), values[~miss], side="left")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return np.append(counts, miss.sum())


def _bin_categorical(values: pd.Series, categories: list) -> np.ndarray:
    counts = [float((values == c).sum()) for c in categories]
    known = values.isin(categories)
    counts.append(float((~known).sum()))  # missing or unseen
    return np.array(counts)


def _spec(field: str) -> str:
    if field in CATEGORIES:
        return "categorical"
    if field in BOOL_FIELDS:
        return "boolean"
    return "numeric"


def build_reference(frame: pd.DataFrame, pd_scores: np.ndarray, bins: int = 10) -> dict:
    ref = {"n": int(len(frame)), "fields": {}}
    cols = {f: frame[f] for f in FIELDS}
    cols[PD_FIELD] = pd.Series(pd_scores, index=frame.index)
    for f, s in cols.items():
        kind = "numeric" if f == PD_FIELD else _spec(f)
        if kind == "numeric":
            edges = _numeric_edges(s.to_numpy(dtype="float64"), bins)
            counts = _bin_numeric(s.to_numpy(dtype="float64"), edges)
            ref["fields"][f] = {"type": kind, "edges": edges}
        else:
            cats = list(CATEGORIES[f]) if kind == "categorical" else [True, False]
            counts = _bin_categorical(s, cats)
            ref["fields"][f] = {"type": kind, "categories": cats}
        ref["fields"][f]["expected"] = [round(float(c) / len(s), 6) for c in counts]
    return ref


def psi(expected, actual) -> float:
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float, moderate: float = 0.10, major: float = 0.25) -> str:
    if value > major:
        return "major"
    if value > moderate:
        return "moderate"
    return "stable"


def drift_report(reference: dict, frame: pd.DataFrame, pd_scores: np.ndarray | None,
                 moderate: float = 0.10, major: float = 0.25) -> dict:
    rows = []
    for f, spec in reference["fields"].items():
        if f == PD_FIELD:
            if pd_scores is None:
                continue
            s = pd.Series(pd_scores)
        elif f in frame:
            s = frame[f]
        else:
            continue
        if spec["type"] == "numeric":
            counts = _bin_numeric(s.to_numpy(dtype="float64"), spec["edges"])
        else:
            counts = _bin_categorical(s, spec["categories"])
        actual = counts / max(counts.sum(), 1)
        value = psi(spec["expected"], actual)
        rows.append({
            "field": f, "type": spec["type"], "psi": round(value, 4),
            "status": status(value, moderate, major),
            "expected": spec["expected"], "actual": [round(float(x), 6) for x in actual],
        })
    rows.sort(key=lambda r: -r["psi"])
    worst = rows[0]["status"] if rows else "stable"
    return {
        "n": int(len(frame)),
        "overall": worst,
        "n_major": sum(r["status"] == "major" for r in rows),
        "n_moderate": sum(r["status"] == "moderate" for r in rows),
        "fields": rows,
    }
