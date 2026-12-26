.PHONY: install lint test check

install:
	uv sync --dev

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

check: lint test
