import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.app import create_app
from credit_risk.model import ModelVersion
from credit_risk.registry import Registry

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"


@pytest.fixture(scope="session")
def prod_dir() -> Path:
    return Registry(ROOT / "models").production_dir()


@pytest.fixture(scope="session")
def model(prod_dir) -> ModelVersion:
    return ModelVersion.load(prod_dir)


@pytest.fixture(scope="session")
def samples() -> list[dict]:
    return json.loads((DATA / "sample_requests.json").read_text())


@pytest.fixture(scope="session")
def golden() -> dict:
    return json.loads((DATA / "golden.json").read_text())


@pytest.fixture()
def client(prod_dir, monkeypatch):
    monkeypatch.delenv("CREDIT_RISK_API_KEY", raising=False)
    with TestClient(create_app(prod_dir)) as c:
        yield c
