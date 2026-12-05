# One-command entry points. `make run` = install pinned deps + full 50-account,
# 2-year simulation under all three scenarios + reports in ./reports.
UV      ?= uv
SEED    ?= 42
IMAGE   ?= yubi-apms:latest
RUN_ARGS = --seed $(SEED) --accounts 50 --clients data/sample/clients.yaml

.PHONY: wordcount help install run run-base run-stress run-adversarial run-csv test cov lint typecheck check bench sample docker-build docker-run clean

help:
	@echo "make run | test | check | bench | docker-build | docker-run | sample | clean"

install:
	$(UV) sync --frozen

run: install
	$(UV) run python -m src.cli run-all $(RUN_ARGS)

run-base: install
	$(UV) run python -m src.cli run --scenario base $(RUN_ARGS)

run-stress: install
	$(UV) run python -m src.cli run --scenario stress $(RUN_ARGS)

run-adversarial: install
	$(UV) run python -m src.cli run --scenario adversarial $(RUN_ARGS)

# Same engine on an external price file (the committed sample CSV demonstrates the schema).
run-csv: install
	$(UV) run python -m src.cli run --scenario base $(RUN_ARGS) --prices data/sample/prices.csv --assets-meta data/sample/assets.csv --out reports/csv

test: install
	$(UV) run pytest --cov=src --cov-report=term-missing:skip-covered

lint: install
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

typecheck: install
	$(UV) run mypy src/compliance src/ledger

# CI-style gate: lint + strict types on the safety-critical modules + full test suite.
check: lint typecheck test

bench: install
	$(UV) run python -m src.reporting.bench --seed $(SEED)

sample: install
	$(UV) run python -m src.cli generate-sample --seed $(SEED) --accounts 50

docker-build:
	docker build -t $(IMAGE) .

docker-run: docker-build
	docker run --rm --network none -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

clean:
	$(UV) run python -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('reports', '.pytest_cache', '.mypy_cache', '.ruff_cache', '.hypothesis')]"

wordcount:
	$(UV) run python scripts/wordcount.py SUBMISSION.md
