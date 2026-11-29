.PHONY: setup lint test run clean

VENV := .venv/bin

setup:
	python3 -m venv .venv
	$(VENV)/pip install --upgrade pip
	$(VENV)/pip install -r requirements.txt pytest ruff

lint:
	$(VENV)/ruff check main.py src/ tests/

test:
	$(VENV)/pytest

run:
	$(VENV)/python main.py

clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__ .pytest_cache .ruff_cache
