#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q milestone34/tests
python milestone34/audit.py
python milestone34/state_audit.py
python milestone34/compact_audit.py
python milestone34/sparse_audit.py
python milestone34/export_circuits.py
python milestone34/resource_depth.py
python milestone34/run.py gate --max-steps 128
python milestone34/prefix_acceptance.py
python milestone34/render.py --prefix
python milestone34/verify_outputs.py --prefix
if [[ ${1:-} != --prefix-only ]]; then
  python milestone34/run.py gate
  python milestone34/acceptance.py
  python milestone34/render.py
  python milestone34/verify_outputs.py
fi
python milestone34/plot.py
if [[ ${1:-} == --full-regression ]]; then
  python -m pytest -q tests milestone{2..34}/tests
fi
