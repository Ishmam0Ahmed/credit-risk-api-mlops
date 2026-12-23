# Credit Risk API: a credit model run as a production service

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2a9d8f)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)
[![ci](https://github.com/Ishmam0Ahmed/credit-risk-api-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishmam0Ahmed/credit-risk-api-mlops/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/License-MIT-yellow)

My [credit-risk scoring project](https://github.com/Ishmam0Ahmed/credit-risk-scoring-home-credit) answered "can a model predict default?". This one answers the next question a bank would ask: **can it run as a service?** It takes the same Kaggle *Home Credit* data (307,511 applicants) and builds what sits around a model in production:

- a **data contract**;
- a **one-command training pipeline**;
- a **quality gate** that blocks bad models;
- a **model registry** with rollback;
- a **FastAPI** service in **Docker**;
- **CI/CD**;
- **drift and fairness monitoring**.

### ▶️ [Open the live demo](https://ishmam0ahmed.github.io/credit-risk-api-mlops/)

The production model runs inside the page, exported tree for tree, and returns the same numbers as the API. On the page you can:

- fill in an application and get the API's exact JSON response with reason codes;
- break the data contract and get the same 422 error the API sends;
- watch real Kaggle test applicants being scored;
- simulate drift scenarios and see the monitor react.

## Results

Every model number comes from a stratified **15% hold-out set (46,127 applicants)** that was not used for training, early stopping or any setting.

| | Result |
|---|---|
| **ROC AUC** | **0.770** (Gini 0.540, KS 0.404) from a 26-field application form |
| Calibration | expected calibration error **0.0025**, Brier 0.0672. Predicted PDs match observed default rates, so they can be used as cut-offs directly |
| Ranking | the riskiest 10% hold **34.6%** of all defaults (default rate 27.9% vs 1.0% in the safest 10%) |
| **Latency** (one request, full API stack) | **p50 4.0 ms, p95 4.7 ms**, p99 5.6 ms; 7.0 ms with reason codes; **21,584 rows/s** in batches of 1,000 |
| **Quality gate** | v1 passed **6/6** checks and was promoted. A weaker challenger (v2) **was blocked** |
| Train/serve skew | **0**: the API code path reproduces the training predictions exactly (max difference 1.1e-16) |
| Browser export | the JavaScript scorer matches LightGBM **exactly** on raw scores, and TreeSHAP matches to within 7e-16 |
| Tests | **59** pytest checks in CI, plus a Docker build and a smoke test of the running container |

Latency was measured in-process with FastAPI's test client on one worker (`reports/train_v1.json`). It includes request validation, feature building, the 526-tree model and the decision policy, but no network.

### What each step adds (same hold-out set)

| Model | AUC | KS | Brier |
|---|---:|---:|---:|
| Average of the 3 bureau scores, no training | 0.718 | 0.326 | – |
| Logistic regression, same 37 features | 0.747 | 0.370 | 0.0685 |
| LightGBM **without** the 3 bureau scores | 0.717 | 0.320 | 0.0703 |
| LightGBM + 4 application columns the API leaves out | 0.768 | 0.401 | 0.0674 |
| **This model** (API contract, 37 features) | **0.770** | **0.404** | **0.0672** |

Two design decisions come from this table. First, asking clients for 4 more columns (organisation type, social-circle defaults, document 3) **does not help** (−0.002), so the contract leaves them out. Second, the bureau scores matter most: without them, LightGBM falls to the level of the untrained bureau-score average. For context, the original project's model reached 0.796 AUC with all 7 Kaggle tables (58 million rows of credit history). This service gives up 0.026 AUC so that a client only needs the application form.

## How it works

```mermaid
flowchart LR
    K[Kaggle notebook<br/>extracts 26 form fields] --> P[credit-risk train]
    P --> E[evaluate on hold-out<br/>AUC, calibration, deciles]
    E --> G{quality gate<br/>6 checks}
    G -- pass --> R[(registry<br/>v1 production)]
    G -- fail --> X[(registry<br/>v2 rejected)]
    R --> D[Docker image<br/>FastAPI + model]
    D --> A[/v1/score/]
    A --> M[monitoring<br/>Prometheus + PSI drift]
    R --> W[JSON export<br/>browser demo]
```

**1. Data contract** (`src/credit_risk/contract.py`). A Pydantic model with 26 fields in plain units (`age_years`, `years_employed`, ...) instead of Kaggle's `DAYS_BIRTH`-style columns. Every field has a type, a range and, where it applies, an allowed list of values. Training converts Kaggle rows into this shape *before* feature engineering, so training and serving share one code path. The contract caught a real problem: **one of Kaggle's 48,744 test applicants has `REGION_RATING = -1`**, and the API rejects it with a 422 instead of scoring it.

**2. Features** (`features.py`). These are 37 row-wise features: bureau-score summaries, loan-to-income and term ratios, employment share of life, and fixed category codes. They are written in plain numpy (a single request goes from 11.6 ms to 0.8 ms compared with pandas). No statistics are learned from the data, so a single request gets exactly the features it would have had inside a training batch. A test checks this.

**3. Training pipeline** (`train.py`, `params.yaml`). `credit-risk train` runs these steps:
- checks the data's md5 against the notebook's output;
- splits the data 70/15/15;
- trains LightGBM with early stopping;
- evaluates the model;
- runs the fairness audit;
- builds the drift reference;
- exports the browser model and checks parity;
- benchmarks latency through the real API;
- runs the gate, registers the version and promotes it if it passed.

Runs are logged to MLflow when it is installed. A run takes about 70 seconds on 2 CPU cores, including the comparison models.

**4. Quality gate** (`gate.py`):

| Check | Rule | v1 | v2 (no bureau scores) |
|---|---|---:|---:|
| hold-out AUC | ≥ 0.75 | 0.770 ✅ | 0.717 ❌ |
| calibration (ECE) | ≤ 0.01 | 0.0025 ✅ | 0.0031 ✅ |
| gender AUC gap | ≤ 0.03 | 0.0013 ✅ | 0.0102 ✅ |
| approval-rate ratio (four-fifths rule) | ≥ 0.80 | 0.92 ✅ | 0.93 ✅ |
| export parity (JSON vs booster) | ≤ 1e-9 | 1.1e-16 ✅ | 1.1e-16 ✅ |
| p95 latency | ≤ 50 ms | 4.7 ✅ | 4.9 ✅ |
| AUC vs production | ≥ production − 0.005 | – | 0.717 vs floor 0.765 ❌ |

**5. Registry** (`registry.py`, `models/`). `models/registry.json` records every version, its metrics, its gate result and which one is in production. Old versions are never deleted, so `credit-risk promote v1` is a one-line rollback. The layout follows MLflow's registry and stays readable without a server.

**6. Policy** (`policy.py`). PD becomes three things:
- a **points score**: 600 points means 50:1 odds of repaying, and every 20 points doubles the odds, the same scale as the original project's scorecard;
- a **decision**: decline at the break-even PD of 16.7%, which follows from the assumed 12% margin and 60% loss given default; refer from 10% up to that line;
- a **risk band**, from A to F.

On the hold-out set the bands work out like this:

| Band | Share of applicants | Default rate |
|---|---:|---:|
| approve (PD < 10%) | 74.4% | 4.1% |
| refer (10% to 16.7%) | 13.4% | 13.3% |
| decline (≥ 16.7%) | 12.2% | 26.3% |

Declining the top band turns away **39.7% of defaulters**. Defaults among the remaining loans fall from 8.1% to **5.5%**, and expected profit rises **10.9%** compared with approving everyone.

**7. API** (`api/app.py`):

| Endpoint | |
|---|---|
| `POST /v1/score` | one applicant → probability of default, points, decision, band; `?explain=true` adds the top 4 TreeSHAP reason codes |
| `POST /v1/score/batch` | up to 1,000 applicants |
| `GET /v1/model` | version, metrics, policy, data checksum, library versions |
| `GET /v1/monitoring/drift` | PSI of the last 2,000 requests against the training data |
| `GET /metrics` | Prometheus counters, decisions, 422s, latency histogram |
| `GET /health`, `GET /ready` | liveness and readiness probes |

The service also supports these:
- an optional API key (`CREDIT_RISK_API_KEY` → `X-API-Key` header);
- a request ID echoed on every response;
- a `x-model-version` header;
- one JSON log line per request, with no applicant data in it.

**8. Monitoring** (`drift.py`, `monitoring.py`). The drift reference stores training distributions for all 26 fields and for the predicted PD (decile bins plus a missing bin). It is compared with incoming traffic using the population stability index: under 0.10 is stable, 0.10–0.25 means investigate, over 0.25 means act. I treated Kaggle's unlabelled test file as the first live traffic:

| Field | PSI | Status |
|---|---:|---|
| `contract_type` | **0.212** | moderate: revolving loans fall from 9.6% of training applicants to 0.9% |
| `goods_price` | 0.085 | stable |
| `ext_source_1` | 0.085 | stable |
| `credit_amount` | 0.070 | stable |
| all 22 other fields and the predicted PD | ≤ 0.068 | stable |

The mean predicted PD stayed at 8.06%. The decision mix moved from 74.4/13.4/12.2 to 73.3/14.5/12.3, so the model can keep serving, with a note to check the contract-type mix.

**9. Fairness** (`fairness.py`). Gender is never a model input or an API field. It is kept only for the audit, which is part of the gate.

| | women | men |
|---|---:|---:|
| applicants (hold-out) | 30,429 | 15,698 |
| actual default rate | 7.0% | 10.2% |
| ROC AUC | 0.765 | 0.766 |
| approval rate | 90.2% | 83.1% |
| default rate among approved | 5.0% | 6.6% |
| good payers declined | **7.9%** | **13.5%** |

The model ranks risk equally well for both groups (AUC gap 0.001) and is calibrated within each (largest gap 0.7%). Approval rates differ because default rates differ, and the ratio (0.92) passes the four-fifths rule. **Not everything is equal, though:** a man who would have repaid is more likely to be declined than a woman who would have (13.5% vs 7.9%). The gate reports this rather than hiding it. Whether to act on it, for example with group-specific cut-offs, is a policy and legal decision for the lender.

## Run it

**With Docker** (the image CI builds and publishes):

```bash
docker run -p 8000:8000 ghcr.io/ishmam0ahmed/credit-risk-api:latest
# or build it yourself
docker compose up --build
```

**From source:**

```bash
pip install -r requirements-dev.txt && pip install -e .
credit-risk serve            # http://localhost:8000/docs
```

**Score an applicant:**

```bash
curl -s 'http://localhost:8000/v1/score?explain=true' \
  -H 'content-type: application/json' \
  -d '{"contract_type":"Cash loans","income_total":180000,"credit_amount":675000,
       "annuity":34600.5,"goods_price":675000,"age_years":41.2,"years_employed":6.5,
       "income_type":"Working","education":"Secondary / secondary special",
       "family_status":"Married","housing_type":"House / apartment","occupation":"Drivers",
       "owns_car":true,"owns_realty":true,"car_age_years":9,"children":1,"family_members":3,
       "region_population_relative":0.0188,"region_rating":2,"years_since_id_change":9.4,
       "years_since_registration_change":13.1,"days_since_phone_change":620,
       "ext_source_1":null,"ext_source_2":0.61,"ext_source_3":0.53,"bureau_enquiries_last_year":1}'
```

```json
{
  "probability_of_default": 0.067822,
  "score": 563,
  "decision": "approve",
  "risk_band": "C",
  "reasons": [
    {"feature": "ext_weighted", "label": "weighted external score", "effect": "lowers risk", "log_odds": -0.2455, "...": "..."},
    {"feature": "occupation", "label": "occupation", "effect": "raises risk", "log_odds": 0.2206, "...": "..."}
  ],
  "request_id": "3f9c0d1e2a4b5c6d",
  "model_version": "v1"
}
```

A request that breaks the contract (`tests/data/invalid_request.json` is the real Kaggle row with region rating −1) gets a 422:

```json
{"error": "request does not match the data contract", "request_id": "...",
 "details": [{"field": "region_rating", "message": "Input should be 1, 2 or 3"}]}
```

## Reproduce the model

1. Run [`notebooks/data_extract.ipynb`](notebooks/data_extract.ipynb) on Kaggle (Run All, about 2 minutes). It finds the competition data by itself and writes `credit_risk_api_data.zip` (11 MB).
2. Unzip the zip into `data/raw/`. The data is git-ignored, because the competition rules forbid redistributing it.
3. Run the pipeline:

```bash
make train         # v1: train, gate, register, promote; writes reports/
make challenger    # v2: the no-bureau model the gate rejects
make samples       # refresh tests/data/ golden outputs for the new production model
make site          # re-export the browser model and rebuild docs/
make test
```

`params.yaml` holds every setting: model parameters, policy margins, gate thresholds and drift limits.

## Tests

CI (`.github/workflows/ci.yml`) runs on every push:

1. lint with `ruff`;
2. run the **59 pytest checks**;
3. build the Docker image;
4. start the container and run `scripts/smoke_test.py` against it;
5. on `main`, publish the image to GitHub Container Registry.

| File | What it guards |
|---|---|
| `test_contract.py` | ranges, enums, unknown fields; the real Kaggle row the contract rejects; Kaggle → contract unit conversion |
| `test_features.py` | ratios, missing values, fixed category codes, no protected attribute, one row equals the same row in a batch |
| `test_api.py` | every endpoint, 422 format, batch limits, API key, request IDs, live drift, Prometheus output |
| `test_golden.py` | **train/serve-skew guard**: the committed model must reproduce 60 committed predictions and reason codes to 1e-9 |
| `test_web_export.py` | the Python tree walker and TreeSHAP, and the **JavaScript scorer under Node**, against LightGBM |
| `test_drift.py` | PSI maths; stable vs shifted vs outage populations |
| `test_registry_and_gate.py` | each gate check fails on its own; register → promote → reject → roll back |
| `test_pipeline_smoke.py` | the whole training pipeline end to end on synthetic Kaggle-shaped data (CI has no real data) |

## Project structure

```
src/credit_risk/
  contract.py      data contract (Pydantic) + Kaggle → contract conversion
  features.py      the only feature code, used by training and serving
  train.py         pipeline: split, train, evaluate, gate, register, MLflow
  gate.py          promotion checks
  registry.py      file-based model registry with rollback
  model.py         loads a version; scores; TreeSHAP reason codes
  policy.py        PD → points, decision, band
  drift.py         PSI reference + reports
  fairness.py      audit by gender
  monitoring.py    Prometheus metrics + rolling drift window
  web_export.py    model → JSON for the browser (+ Python reference TreeSHAP)
  api/app.py       FastAPI service
  cli.py           `credit-risk train | promote | registry | drift | score | export-web | serve`
models/            registry.json, v1 (production), v2 (rejected)
reports/           training reports and the Kaggle-test drift report
web/scorer.js      JavaScript port of the serving path (features, trees, TreeSHAP, PSI)
tests/             59 tests + synthetic data generator + committed samples
scripts/           smoke test, sample/golden builder, site builder + template
notebooks/         Kaggle data-extract notebook
docs/              GitHub Pages demo (built)
```

## Limitations

- **Labels exist only for loans Home Credit approved.** The model has never seen how rejected applicants would have behaved (reject inference is out of scope). The profit figure assumes every referred case is approved after review.
- **The margin (12%) and loss given default (60%) are assumptions**, not Home Credit's numbers. The decline cut-off follows from them.
- **The split is random, not by time.** The data has no application dates, so the hold-out set measures ranking on similar applicants, not how the model ages. That is why the drift monitor exists.
- **The monitor watches inputs and scores, not outcomes.** Defaults arrive months later, and wiring them back in is the next step.
- **In-memory metrics are per worker.** With several uvicorn workers, each one reports its own counters. A real deployment would let Prometheus aggregate them.
- **The demo is not the API.** GitHub Pages only hosts static files, so the page runs the JSON export, which CI checks against LightGBM. The API itself runs from Docker or from source.

## Data

[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle). The repository contains no training data. `tests/data/` holds 400 rows of the unlabelled test file in API format, used for tests and the demo replay.

## License

MIT. See [LICENSE](LICENSE).
