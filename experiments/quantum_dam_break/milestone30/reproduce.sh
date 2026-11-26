#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python milestone30/run.py reference
python milestone30/run.py reference --refine .5
python milestone30/benchmarks.py
python milestone30/run.py gate
python milestone30/acceptance.py
python milestone30/render.py --mode gate
python -m pytest -q milestone30/tests milestone29/tests milestone28/tests milestone27/tests | tee milestone30/results/test_report.txt
if [[ ${1:-} == --full-regression ]]; then
 python -m pytest -q tests milestone{2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30}/tests | tee milestone30/results/full_regression.txt
fi
