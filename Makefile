.PHONY: run check format test test-architecture test-unit test-integration test-native test-all

run:
	uv run loop

check:
	uv --no-cache run ruff check .
	uv --no-cache run ruff format --check .
	git --no-pager diff --check

format:
	uv --no-cache run ruff format .
	uv --no-cache run ruff check --select COM812 --fix .
	uv --no-cache run ruff format .

TEST_RUNNER := uv --no-cache run --no-sync python -I -B tests/run_checks.py

test: test-architecture test-unit

test-unit:
	$(TEST_RUNNER) tests/unit -n auto --maxprocesses=8 --cov=loop --cov-report=term-missing:skip-covered

test-architecture:
	$(TEST_RUNNER) tests/architecture

test-integration:
	$(TEST_RUNNER) --integration

test-native:
	$(TEST_RUNNER) --native

test-all: test test-integration
