.PHONY: install lint test check probe report

install:
	uv sync --dev

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest -v

check: lint test

probe:
	uv run edgebench probe

report:
	uv run edgebench report --db results/raw/m3_quant_pareto.db --out-dir results --plot
