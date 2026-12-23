"""Business policy: probability of default -> points score -> approve / refer / decline."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    margin: float = 0.12
    lgd: float = 0.60
    refer_pd: float = 0.10
    base_score: float = 600
    base_odds: float = 50
    pdo: float = 20

    @classmethod
    def from_params(cls, p: dict) -> Policy:
        s = p.get("score", {})
        return cls(
            margin=p["margin"], lgd=p["lgd"], refer_pd=p["refer_pd"],
            base_score=s.get("base_score", 600), base_odds=s.get("base_odds", 50), pdo=s.get("pdo", 20),
        )

    @property
    def decline_pd(self) -> float:
        """Break-even PD: above it the expected loss outweighs the expected margin."""
        return self.margin / (self.margin + self.lgd)

    @property
    def factor(self) -> float:
        return self.pdo / math.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * math.log(self.base_odds)

    def score(self, pd_: float) -> int:
        p = min(max(pd_, 1e-6), 1 - 1e-6)
        return int(round(self.offset + self.factor * math.log((1 - p) / p)))

    def decide(self, pd_: float) -> str:
        if pd_ >= self.decline_pd:
            return "decline"
        if pd_ >= self.refer_pd:
            return "refer"
        return "approve"

    def expected_profit(self, pd_: float, amount: float) -> float:
        return amount * ((1 - pd_) * self.margin - pd_ * self.lgd)

    def as_dict(self) -> dict:
        return {
            "margin": self.margin, "lgd": self.lgd, "refer_pd": self.refer_pd,
            "decline_pd": round(self.decline_pd, 6), "base_score": self.base_score,
            "base_odds": self.base_odds, "pdo": self.pdo,
            "factor": self.factor, "offset": self.offset,
        }
