#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python milestone32/audit.py
python milestone32/state_audit.py
python milestone32/run.py gate
python milestone32/acceptance.py
python milestone32/render.py
python milestone32/verify_outputs.py
python -m pytest -q milestone32/tests milestone31/tests milestone30/tests milestone29/tests | tee milestone32/results/test_report.txt
if [[ ${1:-} == --full-regression ]]; then
 python -m pytest -q tests milestone{2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32}/tests | tee milestone32/results/full_regression.txt
fi
