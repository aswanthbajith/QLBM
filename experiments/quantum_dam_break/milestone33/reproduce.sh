#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python milestone33/audit.py
python milestone33/angle_audit.py
python milestone33/export_circuits.py
python milestone33/full_register_audit.py
python milestone33/state_audit.py
python milestone33/run.py gate
python milestone33/acceptance.py
python milestone33/render.py
python milestone33/verify_outputs.py
python -m pytest -q milestone33/tests milestone32/tests milestone31/tests | tee milestone33/results/focused_regression.txt
if [[ ${1:-} == --full-regression ]]; then
 python -m pytest -q tests milestone{2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33}/tests | tee milestone33/results/full_regression.txt
fi
