.PHONY: setup test sprint4 charts report api docker-up

PYTHON ?= .venv/bin/python3
PIP ?= .venv/bin/pip
PYTEST ?= .venv/bin/pytest

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install fastapi uvicorn pydantic httpx pytest

test:
	$(PYTEST) -v tests/

sprint4:
	$(PYTHON) scripts/run_sprint4_oof_calibration.py
	$(PYTHON) scripts/run_sprint4_policy_simulation.py
	$(PYTHON) scripts/generate_sprint4_charts.py
	$(PYTHON) scripts/benchmark_api.py

charts:
	$(PYTHON) scripts/generate_sprint4_charts.py

report:
	$(PYTHON) scripts/make_sprint4_report.py

api:
	.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000

docker-up:
	docker compose up --build
