#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q milestone35/tests
python milestone35/audit.py
python milestone35/boundary_audit.py
python milestone35/compact_audit.py
python milestone35/resource_depth.py
python milestone35/address_audit.py
python milestone35/read_audit.py
python milestone35/force_audit.py
python milestone35/state_audit.py
python milestone35/plot.py
python milestone35/run.py gate --max-steps 128
python milestone35/prefix_acceptance.py
python milestone35/render.py --prefix
python milestone35/diagnostics.py --prefix
python milestone35/derivative_export.py --prefix
python milestone35/verify_outputs.py --prefix
if [[ ${1:-} != --prefix-only ]]; then
  python milestone35/run.py gate
  python milestone35/acceptance.py
  python milestone35/render.py
  python milestone35/diagnostics.py
  python milestone35/derivative_export.py
  python milestone35/verify_outputs.py
fi
if [[ ${1:-} == --full-regression ]]; then
  python -m pytest -q tests milestone{2..35}/tests
fi
