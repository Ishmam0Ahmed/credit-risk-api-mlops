"""Command line: `credit-risk <command>`. Run `credit-risk -h` for the list."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="credit-risk", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train, evaluate, gate and register a model version")
    t.add_argument("--name", help="label stored in the registry")
    t.add_argument("--exclude-bureau", action="store_true", help="drop the 3 external bureau scores")
    t.add_argument("--baselines", action="store_true", help="also score comparison models")
    t.add_argument("--no-promote", action="store_true", help="register only, even if the gate passes")

    p = sub.add_parser("promote", help="put a registered version into production (or roll back)")
    p.add_argument("version")
    p.add_argument("--force", action="store_true", help="allow a version that failed the gate")

    sub.add_parser("registry", help="show registered versions")
    sub.add_parser("drift", help="drift report: Kaggle test applicants vs training data")

    s = sub.add_parser("score", help="score a JSON file of applicants (a list or one object)")
    s.add_argument("path")
    s.add_argument("--explain", action="store_true")

    e = sub.add_parser("export-web", help="write the production model as JSON for the browser demo")
    e.add_argument("--out", default="docs/assets/model.json")

    v = sub.add_parser("serve", help="run the API with uvicorn")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)

    if args.cmd == "train":
        from .train import BUREAU, run
        run(name=args.name, exclude=BUREAU if args.exclude_bureau else None,
            with_baselines=args.baselines, promote=not args.no_promote)
    elif args.cmd == "promote":
        from .registry import Registry
        Registry().promote(args.version, force=args.force)
        print(f"{args.version} is now in production")
    elif args.cmd == "registry":
        from .registry import Registry
        print(json.dumps(Registry().read(), indent=2))
    elif args.cmd == "drift":
        from .registry import Registry
        from .train import drift_kaggle
        drift_kaggle(Registry().production_dir())
    elif args.cmd == "score":
        from .contract import Applicant
        from .model import ModelVersion
        from .registry import Registry
        with open(args.path, encoding="utf-8") as f:
            data = json.load(f)
        data = data if isinstance(data, list) else [data]
        mv = ModelVersion.load(Registry().production_dir())
        results, _ = mv.score_requests([Applicant.model_validate(d) for d in data], explain=args.explain)
        print(json.dumps(results, indent=2))
    elif args.cmd == "export-web":
        from pathlib import Path

        from .model import ModelVersion
        from .registry import Registry
        from .web_export import export
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(export(ModelVersion.load(Registry().production_dir())), separators=(",", ":")))
        print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("credit_risk.api.app:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
