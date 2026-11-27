# Running the coupled two-phase QLBM

Open `experiments/quantum_dam_break/milestone38/README.md` for the equations, encoding and file map. Open `experiments/quantum_dam_break/milestone38/RESULTS.md` for the measurements.

## Install on Linux

These commands start in the extracted `qlbm-main` directory. Python 3.12 is the tested interpreter. The CPU extras install the QCFD-Lab backends; `numba` accelerates the bit-packed elementary gates. Specific versions used for this research run are recorded in `milestone38/results/environment.json`.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[cpu]' -r experiments/quantum_dam_break/milestone37/requirements.txt
cd experiments/quantum_dam_break
export PYTHONPATH="$PWD:../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## Execute a short connected evolution

```bash
python - <<'PY'
import numpy as np
from milestone38.solver import evolve
from milestone38.step import Physics
from milestone38.validation import fixture

start = fixture("moving", (4, 4, 4))
end = evolve(start, steps=5, config=Physics(gravity=0), k=48)
phase = end[19:].sum(axis=0)
print("Initial and final liquid volume", start[19:].sum(), phase.sum())
print("Largest hydro population change", np.max(np.abs(end[:19] - start[:19])))
PY
python -m pytest -q milestone38/tests
```

Each input is a NumPy array with shape `(26, z, y, x)`; the first 19 components are hydrodynamic populations. The initial array is quantized once. Consecutive steps use quantum register connections. `evolve(..., storage="pebbled")` selects the alternative with reversible recomputation and returns the same result.

## Reproduce the evidence

Use a new output directory and keep the shell environment set above.

```bash
mkdir -p m38-checks
python -m milestone38.validation --report m38-checks/small.json
python -m milestone38.native_check --report m38-checks/native.json
python -m milestone38.native_check --steps 3 --storage pebbled --report m38-checks/native3.json
python -m milestone38.coherence --report m38-checks/coherence.json
python -m milestone38.history_check --report m38-checks/history.json
python -m milestone38.accounting --report m38-checks/resources.json
python -m milestone38.interface_study --report m38-checks/interfaces.json
python -m milestone38.published_check --fixture milestone38/results/published_fixture.npz --report m38-checks/fortran.json
```

To inspect a native Qiskit circuit, use `TwoPhasePopulationStep(build((2,2,2), k=32)).circuit`, importing `TwoPhasePopulationStep` from `milestone38.qcfd` and `build` from `milestone38.step`. Even this tiny grid has 246,048 logical qubits. `native_check` walks the actual hierarchical circuit and compares all its output bits.

The full-grid benchmark needs several gigabytes of RAM and roughly 1.8 GB of temporary disk. It retains every old population bank. The default checkpoint interval is 64 steps. A fresh run requires a new destination. To restart an interrupted run, pass the same parameters and directory with `--resume`. The reader validates the saved input/configuration signature and the complete register-prefix digest. It restores the independent classical state and its diagnostics separately. Concurrent writers to one directory are rejected.

```bash
python -m milestone38.dam_break --shape 16 16 32 --bits 48 --steps 1280 --output m38-checks/tank
python -m milestone38.compare_archive m38-checks/tank milestone30/results/reference_1 milestone37/results/gate_1 m38-checks/comparison.json
```

To compare the supplied full run directly, use `milestone38/results/dam_break_1280` in place of `m38-checks/tank`. The release ZIP supplies both archived comparison inputs at the paths above. The `fields.npz` file contains measured liquid fractions, physical pressure, three velocity components, all initial and final population words, the independent final populations, and the per-step history. Decode the signed words with `ticks / 2**48`. Grid-axis order is `z,y,x` and velocity components are `x,y,z`.

## Inspect the development history

The ZIP includes a Git bundle named `QLBM-M38-history.bundle` beside the extracted project tree. It contains the recovered source tags from M28 through M37 and the new M38 development commit. From the directory containing the bundle, run

```bash
git clone -b research/m38-coupled-population-step QLBM-M38-history.bundle qlbm-history
git -C qlbm-history log --graph --oneline --decorate --all
git -C qlbm-history diff snapshot-m37..HEAD --stat
git -C qlbm-history diff snapshot-m28..HEAD -- experiments/quantum_dam_break/milestone38
```

`GIT-HISTORY.txt` maps the recorded original commit IDs to the recovered snapshot IDs. The tagged history contains source and compact evidence. The large reference datasets and the finished M38 field archive are supplied in the extracted project tree. The original M28 archive import and earlier public branches have separate histories. The M38 branch is delivered locally in this bundle. [Upstream QCFD-Lab](https://github.com/QCFD-Lab/qlbm)
