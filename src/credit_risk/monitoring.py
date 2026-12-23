"""In-process service metrics (Prometheus text format) and a rolling window for live drift."""

from __future__ import annotations

import threading
import time
from collections import Counter, deque

import numpy as np
import pandas as pd

from .contract import FIELDS
from .drift import drift_report

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)


class Metrics:
    def __init__(self, window: int = 2000):
        self.lock = threading.Lock()
        self.started = time.time()
        self.requests = Counter()          # (endpoint, status) -> count
        self.decisions = Counter()         # decision -> count
        self.validation_errors = 0
        self.latency_counts = Counter()    # bucket -> count (cumulative computed on export)
        self.latency_sum = 0.0
        self.latency_n = 0
        self.recent_latency = deque(maxlen=window)
        self.window = deque(maxlen=window)  # recent (fields dict, pd)

    def observe_request(self, endpoint: str, status: int, seconds: float) -> None:
        with self.lock:
            self.requests[(endpoint, status)] += 1
            if endpoint.startswith("/v1/score"):
                self.latency_sum += seconds
                self.latency_n += 1
                self.recent_latency.append(seconds)
                for b in LATENCY_BUCKETS:
                    if seconds <= b:
                        self.latency_counts[b] += 1
                        break
                else:
                    self.latency_counts["+Inf"] += 1

    def observe_predictions(self, rows: list[dict], results: list[dict]) -> None:
        with self.lock:
            for r, res in zip(rows, results):
                self.decisions[res["decision"]] += 1
                self.window.append((r, res["probability_of_default"]))

    def latency_quantiles(self) -> dict:
        with self.lock:
            lat = np.array(self.recent_latency)
        if len(lat) == 0:
            return {"p50_ms": None, "p95_ms": None, "p99_ms": None}
        return {f"p{q}_ms": round(float(np.percentile(lat, q) * 1000), 2) for q in (50, 95, 99)}

    def drift(self, reference: dict, moderate: float, major: float, min_n: int = 200) -> dict:
        with self.lock:
            items = list(self.window)
        if len(items) < min_n:
            return {"n": len(items), "overall": "not enough traffic", "min_n": min_n, "fields": []}
        frame = pd.DataFrame([r for r, _ in items], columns=FIELDS)
        pds = np.array([p for _, p in items])
        return drift_report(reference, frame, pds, moderate, major)

    def prometheus(self, model_version: str) -> str:
        lines = [
            "# HELP credit_risk_requests_total HTTP requests by endpoint and status.",
            "# TYPE credit_risk_requests_total counter",
        ]
        with self.lock:
            for (ep, st), n in sorted(self.requests.items()):
                lines.append(f'credit_risk_requests_total{{endpoint="{ep}",status="{st}"}} {n}')
            lines += ["# HELP credit_risk_decisions_total Scored applicants by decision.",
                      "# TYPE credit_risk_decisions_total counter"]
            for d in ("approve", "refer", "decline"):
                lines.append(f'credit_risk_decisions_total{{decision="{d}"}} {self.decisions[d]}')
            lines += ["# HELP credit_risk_validation_errors_total Requests rejected by the data contract.",
                      "# TYPE credit_risk_validation_errors_total counter",
                      f"credit_risk_validation_errors_total {self.validation_errors}",
                      "# HELP credit_risk_score_latency_seconds Latency of /v1/score requests.",
                      "# TYPE credit_risk_score_latency_seconds histogram"]
            cum = 0
            for b in LATENCY_BUCKETS:
                cum += self.latency_counts[b]
                lines.append(f'credit_risk_score_latency_seconds_bucket{{le="{b}"}} {cum}')
            cum += self.latency_counts["+Inf"]
            lines.append(f'credit_risk_score_latency_seconds_bucket{{le="+Inf"}} {cum}')
            lines.append(f"credit_risk_score_latency_seconds_sum {self.latency_sum:.6f}")
            lines.append(f"credit_risk_score_latency_seconds_count {self.latency_n}")
        lines += ["# HELP credit_risk_model_info Model version currently served.",
                  "# TYPE credit_risk_model_info gauge",
                  f'credit_risk_model_info{{version="{model_version}"}} 1',
                  f"credit_risk_uptime_seconds {time.time() - self.started:.0f}"]
        return "\n".join(lines) + "\n"
