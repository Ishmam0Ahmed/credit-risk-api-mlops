"""Fairness audit by gender. Gender is used here only; it is never a model input or API field."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .policy import Policy


def audit(y, p, group, policy: Policy) -> dict:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(group)})
    df = df[df["g"].isin(["F", "M"])]
    df["approved"] = df["p"] < policy.decline_pd
    rows = []
    for g, d in df.groupby("g"):
        bad, good = d["y"] == 1, d["y"] == 0
        rows.append({
            "group": {"F": "women", "M": "men"}[g],
            "n": int(len(d)),
            "default_rate": round(float(d["y"].mean()), 4),
            "mean_pd": round(float(d["p"].mean()), 4),
            "auc": round(float(roc_auc_score(d["y"], d["p"])), 4),
            "approval_rate": round(float(d["approved"].mean()), 4),
            "default_rate_if_approved": round(float(d.loc[d["approved"], "y"].mean()), 4),
            "defaulters_declined": round(float((~d.loc[bad, "approved"]).mean()), 4),
            "good_payers_declined": round(float((~d.loc[good, "approved"]).mean()), 4),
        })
    rates = [r["approval_rate"] for r in rows]
    aucs = [r["auc"] for r in rows]
    return {
        "groups": rows,
        "approval_ratio": round(min(rates) / max(rates), 4),
        "auc_gap": round(max(aucs) - min(aucs), 4),
        "calibration_gap": round(max(abs(r["mean_pd"] - r["default_rate"]) for r in rows), 4),
    }
