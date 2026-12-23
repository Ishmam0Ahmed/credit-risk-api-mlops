"""Build the GitHub Pages demo: docs/index.html (+ docs/assets/model.json from `credit-risk export-web`).

Everything shown comes from committed files: reports/, models/, tests/data/ and web/scorer.js.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return json.loads((ROOT / p).read_text())


def main():
    reg = load("models/registry.json")
    prod = reg["production"]
    train = load(f"reports/train_{prod}.json")
    gates = {v: load(f"models/{v}/gate.json") for v in reg["versions"]}
    drift = load("reports/drift_kaggle_test.json")
    reference = load(f"models/{prod}/reference.json")
    samples = load("tests/data/sample_requests.json")
    invalid = load("tests/data/invalid_request.json")

    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from credit_risk.contract import EXAMPLE, Applicant

    schema = Applicant.model_json_schema()
    import subprocess
    collected = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                               capture_output=True, text=True).stdout
    per_file = re.findall(r"^tests/\S+\.py: (\d+)$", collected, flags=re.M)
    found = re.search(r"(\d+) tests? collected", collected)
    n_tests = sum(map(int, per_file)) if per_file else int(found.group(1)) if found else None
    data = {
        "production": prod,
        "registry": reg,
        "metrics": train["metrics"],
        "n_trees": train["n_trees"],
        "data": train["data"],
        "baselines": train.get("baselines", []),
        "calibration": train["calibration"],
        "deciles": train["deciles"],
        "policy": train["policy"],
        "outcomes": train["policy_outcomes"],
        "fairness": train["fairness"],
        "latency": train["latency"],
        "importance": list(train["importance_gain"].items())[:12],
        "importance_total": sum(train["importance_gain"].values()),
        "gates": gates,
        "challenger": load("reports/train_v2.json")["metrics"] if (ROOT / "reports/train_v2.json").exists() else None,
        "drift": {k: drift[k] for k in ("n", "overall", "n_major", "n_moderate", "contract_rejections",
                                         "mean_pd", "decision_mix")},
        "drift_fields": [{k: r[k] for k in ("field", "psi", "status", "actual")} for r in drift["fields"]],
        "reference": reference,
        "samples": samples,
        "invalid": invalid,
        "example": EXAMPLE,
        "schema": schema,
        "n_tests": n_tests,
    }
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    scorer = (ROOT / "web" / "scorer.js").read_text()
    scorer = re.sub(r"^export ", "", scorer, flags=re.M)
    html = (ROOT / "scripts" / "site_template.html").read_text()
    html = html.replace("/*__DATA__*/null", blob).replace("/*__SCORER__*/", scorer)
    out = ROOT / "docs" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html)
    (ROOT / "docs" / ".nojekyll").write_text("")
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} KB), model.json "
          f"{(ROOT / 'docs/assets/model.json').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
