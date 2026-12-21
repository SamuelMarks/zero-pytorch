#!/bin/bash
set -e
echo "Setting up local editable environment..."
if command -v uv >/dev/null 2>&1; then
  uv pip install --override requirements.txt -r requirements-dev.txt
  uv pip install --no-deps -e .
else
  pip install -r requirements.txt build hatch-requirements-txt hatchling interrogate mypy pre-commit "pydantic>=2.0" pytest pytest-cov pytest-xdist ruff torch
  pip install --no-deps "ml-ecosystem-snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.11/ml_ecosystem_snapshots-0.0.11-py3-none-any.whl"
  pip install --no-deps -e .
fi
echo "Done!"
