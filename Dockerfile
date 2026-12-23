# Production image: serves the model that models/registry.json marks as production.
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY pyproject.toml README.md params.yaml ./
COPY src ./src
COPY models ./models
RUN pip install --no-deps . && useradd --create-home --uid 10001 app
USER app

ENV CREDIT_RISK_ROOT=/app \
    PORT=8000 \
    WORKERS=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:${PORT}/ready || exit 1

CMD ["sh", "-c", "uvicorn credit_risk.api.app:app --host 0.0.0.0 --port ${PORT} --workers ${WORKERS} --no-access-log"]
