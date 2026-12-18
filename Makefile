.DEFAULT_GOAL := help
PORT ?= 8767
ARGS ?=
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
VIEWER_PYTHON = $(if $(wildcard runs/studio-env/bin/python),runs/studio-env/bin/python,$(PYTHON))

.PHONY: help run foreground stop setup check test
help:
	@printf '%s\n' \
	  'make run         Open RoboPhysics Studio on port $(PORT)' \
	  'make foreground  Serve the viewer in this terminal' \
	  'make stop        Stop the managed viewer for this checkout' \
	  'make setup       Check Python and prepare NumPy and Numba if missing' \
	  'make check       Test a gripper contact without a browser' \
	  'make test        Run the viewer and launcher tests'

setup:
	@if ! "$(VIEWER_PYTHON)" -c 'import numpy, numba; assert numpy.lib.NumpyVersion(numpy.__version__) >= "1.24.0"' >/dev/null 2>&1; then \
	    "$(PYTHON)" -m venv runs/studio-env && \
	    runs/studio-env/bin/python -m pip install 'numpy>=1.24' 'numba>=0.60'; \
	fi
run: setup
	@"$(VIEWER_PYTHON)" -m robophysics.studio --port "$(PORT)" $(ARGS)
foreground: setup
	@"$(VIEWER_PYTHON)" -m robophysics.studio --foreground --port "$(PORT)" $(ARGS)
stop:
	@"$(VIEWER_PYTHON)" -m robophysics.studio --stop --port "$(PORT)"
check: setup
	@"$(VIEWER_PYTHON)" -m robophysics.studio --check
test: setup
	@"$(VIEWER_PYTHON)" -m unittest discover -s tests -p 'test_viewer*.py'
