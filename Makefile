.DEFAULT_GOAL := help
PY ?= uv run

help: ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install: ## Create venv and install with dev extras
	uv venv -p 3.12 && uv pip install -e ".[dev]"

fmt: ## Format code
	$(PY) ruff format src tests && $(PY) ruff check --fix src tests

lint: ## Lint and type-check
	$(PY) ruff check src tests && $(PY) ruff format --check src tests && $(PY) mypy src

test: ## Run tests with coverage
	$(PY) pytest --cov

eval: ## Run the offline evaluation suite
	ARGUS__OBSERVABILITY__TRACE_EXPORTER=memory $(PY) argus eval

demo: ## Run one research pipeline end to end (offline)
	$(PY) argus research "reliability of tool-using LLM agents" -v

serve: ## Start the API on :8080
	$(PY) argus serve

docker: ## Build and start the compose stack
	docker compose up --build

check: lint test eval ## Everything CI runs

.PHONY: help install fmt lint test eval demo serve docker check
