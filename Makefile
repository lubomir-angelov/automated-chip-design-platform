PYTHON ?= .venv/bin/python

.DEFAULT_GOAL := check
.PHONY: install lint format typecheck test check demo

install:  ## Create .venv with pinned dependencies and the package
	uv venv --allow-existing .venv
	uv pip install --python $(PYTHON) -r requirements.txt -e .

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .

typecheck:
	$(PYTHON) -m mypy

test:
	$(PYTHON) -m pytest

check: lint typecheck test

demo:  ## Synthetic closed-loop demo; writes to experiments/demo_registry
	$(PYTHON) -m photonic_engineering.cli demo --registry experiments/demo_registry
