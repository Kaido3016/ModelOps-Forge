.PHONY: help install lint fmt test train serve pipeline drift-demo docker clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install the package with dev extras (editable)
	pip install -e ".[dev]"

lint: ## Run ruff checks
	ruff check .

fmt: ## Auto-format with ruff
	ruff check --fix .
	ruff format .

test: ## Run the test suite
	pytest

train: ## Run the full train -> evaluate -> register pipeline
	python -m mlpipe.train

pipeline: train ## Alias for `train` (the end-to-end flow)

serve: ## Serve the model API on :8000
	python -m mlpipe.serve

drift-demo: ## Print a drift report for a synthetically shifted batch
	python -m mlpipe.pipeline drift-demo

docker: ## Build and run the API in Docker
	docker compose up --build

clean: ## Remove generated artifacts
	rm -rf models artifacts mlruns data/dataset.csv .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
