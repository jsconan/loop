.PHONY: run check format test test-architecture test-unit test-integration test-all

run:
	uv run loop

check:
	uv --no-cache run ruff check .
	uv --no-cache run ruff format --check .
	git --no-pager diff --check

format:
	uv --no-cache run ruff format .

test: test-architecture test-unit

test-unit:
	PYTHONDONTWRITEBYTECODE=1 uv --no-cache run --no-sync pytest tests/unit -n auto --maxprocesses=8 --cov=loop --cov-report=term-missing:skip-covered

test-architecture:
	PYTHONDONTWRITEBYTECODE=1 uv --no-cache run --no-sync pytest tests/architecture

test-integration:
	PYTHONDONTWRITEBYTECODE=1 uv --no-cache run --no-sync pytest tests/integration

test-all:
	PYTHONDONTWRITEBYTECODE=1 uv --no-cache run --no-sync pytest tests/architecture tests/unit tests/integration --cov=loop --cov-report=term-missing:skip-covered
