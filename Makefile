# Handy shortcuts for local use. Falls back to the system Python when no
# .venv exists, so `make run` also works right after cloning (the views
# above still apply: create .venv and install requirements first).

PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
STREAMLIT := $(if $(wildcard .venv/bin/streamlit),.venv/bin/streamlit,$(PY) -m streamlit)

.PHONY: run test check help

help: ## Show available targets
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk -F ':.*?## ' '{printf "  %-8s %s\n", $$1, $$2}'

run: ## Start the Streamlit app on http://localhost:8501
	$(STREAMLIT) run app.py

test: ## Run the regression suite (tests/)
	$(PY) -m pytest -q tests

check: ## Repository artifact guard (same check as CI)
	$(PY) .github/scripts/check_repository_artifacts.py
