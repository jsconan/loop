.PHONY: run check format test test-architecture test-unit test-integration test-native test-all

run:
	uv run loop

check:
	uv --no-cache run ruff check .
	uv --no-cache run ruff format --check .
	git --no-pager diff --check

format:
	uv --no-cache run ruff format .

# Keep test recipes literal for executable discovery before sandbox approval.
test: test-architecture test-unit

test-unit:
	uv --no-cache run --no-sync python -I -B tests/run_checks.py tests/unit -n auto --maxprocesses=8 --cov=loop --cov-report=term-missing:skip-covered

test-architecture:
	uv --no-cache run --no-sync python -I -B tests/run_checks.py tests/architecture

test-integration:
	uv --no-cache run --no-sync python -I -B tests/run_checks.py tests/integration

test-native:
	uv --no-cache run --no-sync python -I -B tests/run_checks.py --native

test-all: test test-integration
