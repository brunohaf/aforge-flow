# Recipes are plain commands so they run under sh and cmd.exe alike.

.DEFAULT_GOAL := help
.SUFFIXES:
MAKEFLAGS += --no-builtin-rules --warn-undefined-variables

UV   ?= uv
ARGS ?=

# --no-sync: runs never add/remove packages; deps-install owns the environment.
RUN := $(UV) run --no-sync

define HELP
Setup
  deps-install   Install .venv from uv.lock with all extras
  deps-update    Re-resolve uv.lock to the newest allowed versions

Quality (extra pytest flags go in ARGS)
  check          lint, format-check, typecheck and coverage (what CI runs)
  tests          CPU test suite; models are faked, nothing downloads
  tests-gpu      Real-model tests; needs CUDA and downloads weights
  coverage       Tests with the 85% coverage gate
  lint           Ruff lint
  format         Ruff format and lint fixes
  format-check   Fail if formatting is off
  typecheck      mypy over the package
endef

.PHONY: help deps-install deps-update tests tests-gpu coverage lint format format-check typecheck check

help:
	$(info $(HELP))
	@:

deps-install:
	$(UV) sync --frozen --all-extras

deps-update:
	$(UV) lock --upgrade

tests:
	$(RUN) pytest $(ARGS)

tests-gpu: export RUN_GPU_TESTS := 1
tests-gpu:
	$(RUN) pytest -m gpu $(ARGS)

coverage:
	$(RUN) pytest --cov $(ARGS)

lint:
	$(RUN) ruff check src tests

format:
	$(RUN) ruff format src tests
	$(RUN) ruff check --fix src tests

format-check:
	$(RUN) ruff format --check src tests

typecheck:
	$(RUN) mypy src/aforge_flow

check: lint format-check typecheck coverage
