# Handy shortcuts for local use (Linux/macOS). Windows users: use
# scripts\setup.bat/start.bat/setup.ps1/start.ps1, or Docker – see README.md.
# On Linux/macOS the quickest path is simply:  ./scripts/setup.sh && ./scripts/start.sh

PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
STREAMLIT := $(if $(wildcard .venv/bin/streamlit),.venv/bin/streamlit,$(PY) -m streamlit)

.PHONY: setup run doctor demo test check docker-build docker-up docker-down help

setup: ## Automated setup: .venv, dependencies, data dirs (idempotent)
	./scripts/setup.sh

run: ## Start the app (auto-setup on first run) on http://127.0.0.1:8501
	./scripts/start.sh

doctor: ## Check the installation and explain any problems
	./scripts/doctor.sh

demo: ## Seed synthetic demo portraits (no personal photos needed)
	$(PY) scripts/demo_data.py

test: ## Run the regression suite (tests/)
	$(PY) -m pytest -q tests

check: ## Repository artifact guard (same check as CI)
	$(PY) .github/scripts/check_repository_artifacts.py

docker-build: ## Build the Docker image (face-search:local)
	docker build -t face-search:local .

docker-up: ## Start with Docker Compose on http://127.0.0.1:8501
	docker compose up --build

docker-down: ## Stop the Docker Compose stack (data volume is kept)
	docker compose down

help: ## Show available targets
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk -F ':.*?## ' '{printf "  %-14s %s\n", $$1, $$2}'
