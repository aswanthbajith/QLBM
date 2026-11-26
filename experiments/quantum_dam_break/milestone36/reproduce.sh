#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q milestone36/tests
python milestone36/audit.py
python milestone36/state_audit.py
python milestone36/compact_audit.py
python milestone36/joint_audit.py
python milestone36/profile_audit.py
python milestone36/norm_audit.py
python milestone36/plot.py
python milestone36/run.py gate --max-steps 128
python milestone36/prefix_acceptance.py
python milestone36/render.py phase_matched --prefix
python milestone36/diagnostics.py --prefix
python milestone36/verify_outputs.py --prefix
if [[ ${1:-} != --prefix-only ]]; then
 python milestone36/run.py gate
 python milestone36/acceptance.py
 python milestone36/render.py
 python milestone36/diagnostics.py
 python milestone36/verify_outputs.py
fi
if [[ ${1:-} == --full-regression ]]; then python -m pytest -q tests milestone{2..36}/tests; fi
