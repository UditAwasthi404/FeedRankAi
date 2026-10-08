.PHONY: install dev test lint format generate-data train evaluate explain benchmark build-index docker-up docker-down serve clean help

# Variables
PYTHON = python
PIP = pip

help:
	@echo "FeedRankAI Command Reference:"
	@echo "  install        Install dependencies locally"
	@echo "  dev            Run application locally in development mode"
	@echo "  test           Execute test suite via pytest"
	@echo "  lint           Run code quality audits (ruff, mypy)"
	@echo "  format         Auto-format code via ruff"
	@echo "  generate-data  Trigger synthetic data generator CLI script"
	@echo "  train          Execute ranking model training CLI pipeline"
	@echo "  evaluate       Run model evaluation metrics reporting CLI"
	@echo "  explain        Generate model explainability visualizations"
	@echo "  benchmark      Run benchmarking process across all models"
	@echo "  build-index    Construct and save FAISS index for candidate retriever"
	@echo "  docker-up      Spin up multi-container docker services"
	@echo "  docker-down    Tear down running docker services"
	@echo "  serve          Start production FastAPI app locally"
	@echo "  clean          Remove log caches, compiled python segments, dynamic folders"

install:
	$(PIP) install -e .[dev]

dev:
	uvicorn feedrankai.app.api.main:create_app --reload --host 127.0.0.1 --port 8000 --factory

test:
	pytest tests/ -v

lint:
	ruff check feedrankai/ tests/ scripts/
	mypy feedrankai/

format:
	ruff format feedrankai/ tests/ scripts/

generate-data:
	$(PYTHON) scripts/generate_data.py --config configs/simulation.yaml --output data/raw/

train:
	$(PYTHON) scripts/train.py --model-type xgboost --config configs/xgboost.yaml

evaluate:
	$(PYTHON) scripts/evaluate.py --model-type xgboost --version latest

explain:
	$(PYTHON) scripts/evaluate.py --model-type xgboost --version latest --explain

benchmark:
	$(PYTHON) scripts/benchmark.py --config configs/default.yaml

build-index:
	$(PYTHON) scripts/build_index.py --embeddings-path data/processed/embeddings.parquet --output data/processed/faiss.index

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

serve:
	uvicorn feedrankai.app.api.main:create_app --host 0.0.0.0 --port 8000 --factory

clean:
	rm -rf `find . -name __pycache__`
	rm -f `find . -type f -name '*.py[co]' `
	rm -rf .pytest_cache .mypy_cache
	rm -rf feedrankai.egg-info
