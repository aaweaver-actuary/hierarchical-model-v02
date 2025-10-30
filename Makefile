PYTHON=python3
SRC=src
TESTS=tests

.PHONY: lint test coverage check

lint:
	uv run ruff check --fix .
	uv run ruff format .
	uv run ty check .

test:
	uv run pytest --maxfail=1 --disable-warnings $(TESTS)

coverage:
	uv run pytest --cov=$(SRC) --cov-report=term-missing --cov-fail-under=95 $(TESTS)

check: lint test coverage
