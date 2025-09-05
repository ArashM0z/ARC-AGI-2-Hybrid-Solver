.PHONY: install dev lint test docker clean
install: ; pip install -e .
dev: ; pip install -e ".[dev]"
llm: ; pip install -e ".[dev,llm]"
lint: ; ruff check src tests
test: ; pytest --cov=arc --cov-report=term-missing
docker: ; docker build -t arc-prize:latest .
clean: ; rm -rf build dist *.egg-info .pytest_cache .ruff_cache
