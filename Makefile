.PHONY: install data train challenger test lint serve docker-build docker-run smoke site all

install:            ## dev install
	pip install -r requirements-dev.txt && pip install -e .

train:              ## train + gate + register (+ promote if the gate passes); needs data/raw/
	credit-risk train --baselines

challenger:         ## a deliberately weaker challenger, to see the gate reject it
	credit-risk train --exclude-bureau --name no-bureau-challenger

samples:            ## refresh committed test samples + golden outputs after promoting a model
	python scripts/make_samples.py

test:
	pytest

lint:
	ruff check src tests scripts

serve:
	credit-risk serve --port 8000

docker-build:
	docker build -t credit-risk-api:latest .

docker-run:
	docker run --rm -p 8000:8000 credit-risk-api:latest

smoke:              ## hit a running API with a real applicant
	python scripts/smoke_test.py http://localhost:8000

site:               ## rebuild the GitHub Pages demo in docs/
	credit-risk export-web && python scripts/build_site.py
