"""Model metrics: discrimination, calibration, ranking tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve


def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error over equal-count bins."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    total = 0.0
    for chunk in np.array_split(order, bins):
        total += abs(p[chunk].mean() - y[chunk].mean()) * len(chunk) / len(p)
    return float(total)


def metrics(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {
        "auc": round(float(auc), 4),
        "gini": round(float(2 * auc - 1), 4),
        "ks": round(ks_stat(y, p), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))), 5),
        "ece": round(ece(y, p), 5),
    }


def calibration_table(y, p, bins: int = 10) -> list[dict]:
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    rows = []
    for i, chunk in enumerate(np.array_split(order, bins)):
        rows.append({
            "bin": i + 1, "n": int(len(chunk)),
            "mean_pd": round(float(p[chunk].mean()), 5),
            "default_rate": round(float(y[chunk].mean()), 5),
        })
    return rows


def decile_table(y, p) -> list[dict]:
    """Deciles from riskiest (1) to safest (10) with capture of defaults."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).sort_values("p", ascending=False)
    df["decile"] = np.repeat(np.arange(1, 11), int(np.ceil(len(df) / 10)))[: len(df)]
    total_bad = df["y"].sum()
    rows, cum = [], 0
    for d, g in df.groupby("decile"):
        cum += g["y"].sum()
        rows.append({
            "decile": int(d), "n": int(len(g)),
            "min_pd": round(float(g["p"].min()), 5), "max_pd": round(float(g["p"].max()), 5),
            "default_rate": round(float(g["y"].mean()), 5),
            "cum_capture": round(float(cum / total_bad), 4),
        })
    return rows
