"""FastAPI service: score loan applicants with the production model.

Run locally:   credit-risk serve            (or: uvicorn credit_risk.api.app:app)
Docs:          http://localhost:8000/docs   (OpenAPI, generated from the data contract)
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..config import load_params
from ..contract import Applicant
from ..model import ModelVersion
from ..monitoring import Metrics
from ..registry import Registry

log = logging.getLogger("credit_risk.api")
MAX_BATCH = 1000


class Reason(BaseModel):
    feature: str
    label: str
    fields: list[str]
    effect: str
    log_odds: float


class ScoreResult(BaseModel):
    probability_of_default: float = Field(description="Calibrated probability the loan defaults")
    score: int = Field(description="Points score: 600 = 50:1 odds of repaying, +20 doubles the odds")
    decision: str = Field(description="approve | refer (manual review) | decline")
    risk_band: str = Field(description="A (lowest risk) to F")
    reasons: list[Reason] | None = Field(None, description="Top TreeSHAP reason codes (with explain=true)")


class ScoreResponse(ScoreResult):
    request_id: str
    model_version: str


class BatchRequest(BaseModel):
    applicants: list[Applicant] = Field(min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    request_id: str
    model_version: str
    results: list[ScoreResult]


def _model_dir() -> Path:
    if os.environ.get("CREDIT_RISK_MODEL_DIR"):
        return Path(os.environ["CREDIT_RISK_MODEL_DIR"])
    return Registry().production_dir()


def create_app(model_dir: str | Path | None = None) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = Path(model_dir) if model_dir else _model_dir()
        state["model"] = ModelVersion.load(path)
        state["reference"] = json.loads((path / "reference.json").read_text())
        state["drift_cfg"] = load_params()["drift"]
        state["metrics"] = Metrics()
        log.info(json.dumps({"event": "model_loaded", "version": state["model"].version, "path": str(path)}))
        yield
        state.clear()

    app = FastAPI(
        title="Credit Risk Scoring API",
        version=__version__,
        description=(
            "Scores a loan application with a LightGBM model trained on 307,511 Home Credit "
            "applicants. Returns a calibrated probability of default, a points score, an "
            "approve / refer / decline decision and, on request, TreeSHAP reason codes."
        ),
        lifespan=lifespan,
    )

    def model() -> ModelVersion:
        return state["model"]

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        expected = os.environ.get("CREDIT_RISK_API_KEY")
        if expected and x_api_key != expected:
            raise HTTPException(status_code=401, detail="missing or invalid X-API-Key header")

    @app.middleware("http")
    async def observe(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        t0 = time.perf_counter()
        response = await call_next(request)
        dt = time.perf_counter() - t0
        response.headers["x-request-id"] = rid
        response.headers["x-model-version"] = state["model"].version if "model" in state else "none"
        if "metrics" in state:
            state["metrics"].observe_request(request.url.path, response.status_code, dt)
        log.info(json.dumps({
            "event": "request", "request_id": rid, "method": request.method, "path": request.url.path,
            "status": response.status_code, "latency_ms": round(dt * 1000, 2),
        }))
        return response

    @app.exception_handler(RequestValidationError)
    async def contract_violation(request: Request, exc: RequestValidationError):
        if "metrics" in state:
            state["metrics"].validation_errors += 1
        errors = [
            {"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={
            "error": "request does not match the data contract",
            "request_id": getattr(request.state, "request_id", None),
            "details": errors,
        })

    @app.get("/", tags=["service"])
    def root():
        return {"service": "credit-risk-api", "docs": "/docs", "health": "/health",
                "model_version": state["model"].version}

    @app.get("/health", tags=["service"])
    def health():
        return {"status": "ok"}

    @app.get("/ready", tags=["service"])
    def ready():
        if "model" not in state:
            raise HTTPException(status_code=503, detail="model not loaded")
        return {"status": "ready", "model_version": state["model"].version}

    @app.get("/v1/model", tags=["model"], dependencies=[Depends(require_key)])
    def model_info(m: ModelVersion = Depends(model)):
        meta = m.metadata
        return {k: meta[k] for k in (
            "version", "trained_at", "algorithm", "n_trees", "features", "metrics",
            "policy", "data", "libraries",
        ) if k in meta}

    @app.post("/v1/score", response_model=ScoreResponse, response_model_exclude_none=True,
              tags=["scoring"], dependencies=[Depends(require_key)])
    def score(applicant: Applicant, request: Request,
              explain: bool = Query(False, description="add TreeSHAP reason codes"),
              m: ModelVersion = Depends(model)):
        results, _ = m.score_requests([applicant], explain=explain)
        state["metrics"].observe_predictions([applicant.model_dump()], results)
        return {"request_id": request.state.request_id, "model_version": m.version, **results[0]}

    @app.post("/v1/score/batch", response_model=BatchResponse, response_model_exclude_none=True,
              tags=["scoring"], dependencies=[Depends(require_key)])
    def score_batch(body: BatchRequest, request: Request,
                    explain: bool = Query(False), m: ModelVersion = Depends(model)):
        results, _ = m.score_requests(body.applicants, explain=explain)
        state["metrics"].observe_predictions([a.model_dump() for a in body.applicants], results)
        return {"request_id": request.state.request_id, "model_version": m.version, "results": results}

    @app.get("/v1/monitoring/drift", tags=["monitoring"], dependencies=[Depends(require_key)])
    def live_drift():
        cfg = state["drift_cfg"]
        report = state["metrics"].drift(state["reference"], cfg["moderate"], cfg["major"])
        report["fields"] = [{k: r[k] for k in ("field", "psi", "status")} for r in report["fields"]]
        return report

    @app.get("/v1/monitoring/latency", tags=["monitoring"])
    def latency():
        return state["metrics"].latency_quantiles()

    @app.get("/metrics", tags=["monitoring"], response_class=PlainTextResponse)
    def prometheus():
        return state["metrics"].prometheus(state["model"].version)

    return app


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(message)s")


_configure_logging()
app = create_app()
