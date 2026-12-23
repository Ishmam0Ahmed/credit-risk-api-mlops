"""A trained model version: booster + the metadata needed to serve it exactly as it was trained."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .contract import applicants_to_frame
from .features import FEATURE_LABELS, FEATURE_SOURCES, build_features
from .policy import Policy


@dataclass
class Scored:
    pd: np.ndarray                    # probability of default
    raw: np.ndarray                   # log-odds from the booster
    contributions: np.ndarray | None  # TreeSHAP contributions in log-odds, shape (n, n_features + 1)


@dataclass
class ModelVersion:
    version: str
    booster: lgb.Booster
    metadata: dict
    policy: Policy
    features: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> ModelVersion:
        path = Path(path)
        meta = json.loads((path / "metadata.json").read_text())
        booster = lgb.Booster(model_file=str(path / "model.txt"))
        features = meta["features"]
        if booster.feature_name() != features:
            raise ValueError(f"{path}: booster features do not match metadata.json")
        return cls(meta["version"], booster, meta, Policy(**{
            k: meta["policy"][k] for k in ("margin", "lgd", "refer_pd", "base_score", "base_odds", "pdo")
        }), features)

    def matrix(self, frame: pd.DataFrame) -> pd.DataFrame:
        return build_features(frame)[self.features]

    def score_frame(self, frame: pd.DataFrame, explain: bool = False) -> Scored:
        X = self.matrix(frame).to_numpy()   # numpy skips pandas checks: ~0.1 ms instead of ~0.5 ms
        raw = self.booster.predict(X, raw_score=True)
        pd_ = 1.0 / (1.0 + np.exp(-raw))
        contrib = self.booster.predict(X, pred_contrib=True) if explain else None
        return Scored(pd_, raw, contrib)

    def score_requests(self, applicants: list, explain: bool = False) -> tuple[list[dict], Scored]:
        frame = applicants_to_frame(applicants)
        s = self.score_frame(frame, explain=explain)
        out = []
        for i in range(len(frame)):
            p = float(s.pd[i])
            item = {
                "probability_of_default": round(p, 6),
                "score": self.policy.score(p),
                "decision": self.policy.decide(p),
                "risk_band": risk_band(p),
            }
            if explain:
                item["reasons"] = self.reasons(s.contributions[i])
            out.append(item)
        return out, s

    def reasons(self, contrib_row: np.ndarray, top: int = 4) -> list[dict]:
        """Top features pushing risk up and down (TreeSHAP, in log-odds)."""
        vals = contrib_row[:-1]
        order = np.argsort(-np.abs(vals))
        rows = []
        for j in order[: top * 2]:
            if abs(vals[j]) < 1e-4:
                continue
            name = self.features[j]
            rows.append({
                "feature": name,
                "label": FEATURE_LABELS.get(name, name),
                "fields": FEATURE_SOURCES.get(name, [name]),
                "effect": "raises risk" if vals[j] > 0 else "lowers risk",
                "log_odds": round(float(vals[j]), 4),
            })
            if len(rows) == top:
                break
        return rows


def risk_band(p: float) -> str:
    for cut, band in ((0.03, "A"), (0.05, "B"), (0.08, "C"), (0.12, "D"), (0.20, "E")):
        if p < cut:
            return band
    return "F"
