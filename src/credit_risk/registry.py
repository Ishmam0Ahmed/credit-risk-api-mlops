"""A small file-based model registry.

``models/registry.json`` records every version that was trained, whether it passed the quality
gate, and which version is in production. Each version lives in ``models/<version>/``:

* ``model.txt``      LightGBM booster
* ``metadata.json``  features, category codes, policy, metrics, data checksum, library versions
* ``reference.json`` training distributions used by the drift monitor
* ``gate.json``      the quality-gate result that decided promotion

Rolling back is one command (``credit-risk promote <older version>``) because old versions are
never deleted. The same layout works with MLflow's registry; MLflow tracking is optional here.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import MODELS_DIR


class Registry:
    def __init__(self, root: str | Path = MODELS_DIR):
        self.root = Path(root)
        self.path = self.root / "registry.json"

    def read(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {"production": None, "versions": {}}

    def write(self, reg: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(reg, indent=2) + "\n")

    def next_version(self) -> str:
        n = len(self.read()["versions"]) + 1
        return f"v{n}"

    def version_dir(self, version: str) -> Path:
        return self.root / version

    def production(self) -> str | None:
        return self.read()["production"]

    def production_dir(self) -> Path:
        v = self.production()
        if v is None:
            raise LookupError(f"no production model in {self.path}; run `credit-risk train`")
        return self.version_dir(v)

    def register(self, version: str, summary: dict, passed: bool) -> None:
        reg = self.read()
        reg["versions"][version] = {
            **summary,
            "gate_passed": passed,
            "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "candidate" if passed else "rejected",
        }
        self.write(reg)

    def promote(self, version: str, force: bool = False) -> None:
        reg = self.read()
        if version not in reg["versions"]:
            raise KeyError(f"unknown version {version}")
        info = reg["versions"][version]
        if not info["gate_passed"] and not force:
            raise PermissionError(f"{version} failed the quality gate; use --force to override")
        old = reg["production"]
        if old and old in reg["versions"] and old != version:
            reg["versions"][old]["status"] = "archived"
        info["status"] = "production"
        info["promoted_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        reg["production"] = version
        reg.setdefault("history", []).append({"production": version, "previous": old, "at": info["promoted_at"]})
        self.write(reg)
