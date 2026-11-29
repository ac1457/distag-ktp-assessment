.PHONY: setup lint test run clean

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt pytest ruff

lint:
	ruff check main.py src/ tests/

test:
	pytest

run:
	python main.py

clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__ .pytest_cache .ruff_cache
