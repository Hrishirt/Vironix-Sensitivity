.PHONY: help venv install download train train-synth predict api test docker-build docker-train docker-up clean

PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
export PYTHONPATH := src

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

venv: ## Create virtualenv
	$(PYTHON) -m venv $(VENV)

install: venv ## Install dependencies
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

download: ## Download GDSC raw data
	$(PY) scripts/download_data.py

train: ## Train on real GDSC data
	$(PY) scripts/train.py

train-synth: ## Train on synthetic data (offline)
	USE_SYNTHETIC_DATA=true $(PY) scripts/train.py --no-db

evaluate: ## Research evaluation: CV benchmark + drug-holdout + report
	$(PY) scripts/evaluate.py --targets

report: ## Rebuild the Markdown evaluation report from existing artifacts
	$(PY) -m drug_pipeline.pipeline.report

predict: ## Example prediction (requires trained artifacts)
	$(PY) scripts/predict.py --cell-line CL-0000 --smiles "COc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC" --drug-name Erlotinib

api: ## Run the API locally
	$(PY) -m uvicorn drug_pipeline.api.main:app --reload --port 8000

test: ## Run tests
	$(PY) -m pytest

docker-build: ## Build the Docker image
	docker compose build

docker-train: ## Run training inside Docker
	docker compose --profile train run --rm train

docker-up: ## Start Postgres + API
	docker compose up

clean: ## Remove artifacts and caches
	rm -rf artifacts/* data/interim/* .pytest_cache **/__pycache__
