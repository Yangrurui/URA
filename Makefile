PYTHON ?= python3

.PHONY: help install install-dev check-paths test-paths test-cpu verify-v8 compile-check check

help:
	@echo "Available targets:"
	@echo "  make install        Install package in editable mode (core deps)"
	@echo "  make install-dev    Install package in editable mode with dev/test deps"
	@echo "  make check-paths    Inspect resolved external asset paths on this host"
	@echo "  make compile-check  Verify Python syntax across ura/, scripts/, tests/"
	@echo "  make test-paths     Run path configuration and packaging unit tests"
	@echo "  make test-cpu       Run CPU unit tests (CUDA disabled)"
	@echo "  make verify-v8      Recompute and verify archived v8 tables/report/tests offline"
	@echo "  make check          Run compile-check + test-paths + verify-v8"

install:
	$(PYTHON) -m pip install -e . --no-build-isolation

install-dev:
	$(PYTHON) -m pip install -e ".[dev]" --no-build-isolation

check-paths:
	$(PYTHON) -m ura.paths

compile-check:
	$(PYTHON) -m compileall -q ura scripts tests

test-paths:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -m pytest tests/test_paths.py

test-cpu:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -m pytest tests/test_*.py

verify-v8:
	$(PYTHON) -B verification/summarize_v8.py | cmp - verification/results/v8/summary.json
	$(PYTHON) -B verification/report_v8.py | cmp - verification/report_v8.html
	$(PYTHON) -B verification/test_trace.py
	bash verification/test_idle_device.sh

check: compile-check test-paths verify-v8
