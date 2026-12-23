"""Write the small committed samples used by tests, CI and the demo (needs the Kaggle extract).

* tests/data/sample_requests.json  400 Kaggle *test* applicants (unlabelled) in API format
* tests/data/golden.json           60 of them with the production model's exact outputs
* tests/data/invalid_request.json  the one Kaggle test row the data contract rejects

The golden file is the train/serve-skew guard: CI re-scores these rows with the committed model
and fails if any probability moves. Regenerate it after promoting a new model.
"""

import json
from pathlib import Path

import numpy as np

from credit_risk.config import ROOT, load_params
from credit_risk.contract import from_kaggle, to_records, validate_frame
from credit_risk.data import load_raw
from credit_risk.model import ModelVersion
from credit_risk.registry import Registry

out = ROOT / "tests" / "data"
out.mkdir(parents=True, exist_ok=True)
raw, _ = load_raw(load_params()["data"]["dir"], "application_test")
fields = from_kaggle(raw)
ok, _ = validate_frame(fields)
sample = fields[ok].sample(400, random_state=7)
recs = to_records(sample)
Path(out / "sample_requests.json").write_text(json.dumps(recs, indent=1) + "\n")

mv = ModelVersion.load(Registry().production_dir())
results, scored = mv.score_requests(recs[:60], explain=True)
golden = [
    {"request": r, "response": res, "raw": float(raw_), "contributions": [float(c) for c in contrib]}
    for r, res, raw_, contrib in zip(recs[:60], results, scored.raw, scored.contributions)
]
Path(out / "golden.json").write_text(json.dumps({"model_version": mv.version, "cases": golden}, indent=1) + "\n")
bad = to_records(fields[~ok])[0]
Path(out / "invalid_request.json").write_text(json.dumps(bad, indent=1) + "\n")
print(f"wrote {len(recs)} sample requests, {len(golden)} golden cases (model {mv.version}); "
      f"mean PD {np.mean(scored.pd):.4f}")
