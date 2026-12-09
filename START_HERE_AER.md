# 800-step Qiskit Aer dam break

This is the same 48 × 24 2D tank, equations, parameters and wall rule as the phase-tagged dam break. Use the command below for the established stable setup (gravity 0.00055 and phase amplitude 0.68). The bundle is based on the QCFD-Lab fork's dam-break snapshot and includes the phase-tagged overlay.

## Run on Ubuntu

Open a terminal in this extracted project directory (the directory with `pyproject.toml`). Use Python 3.12 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cpu,dev]' pillow jupyterlab
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.two_phase_dam_break \
  --mode aer --steps 800 --gravity 0.00055 --phase-amplitude 0.68 \
  --save-every 10 --aer-threads 2 --progress --gif \
  --output qlbm-output/aer-dam-break
```

If you already have a compatible virtual environment for this repository, activate it instead. The full run is slower than the NumPy version. It prints progress after step 1 and every 100 steps. The first run can be shortened to `--steps 3` for a smoke test.

To run through Jupyter, launch `python -m jupyterlab --port=8890` from the same directory and open `notebooks/08_Aer_800_Step_Dam_Break.ipynb`.

## What runs at each timestep

1. **CPU:** compute collision and gravity, then encode the post-collision flow and phase arrays as signed, phase-tagged amplitudes.
2. **Aer on CPU:** load that statevector and execute the same 19-qubit controlled-X wall-streaming circuit as Notebook 07, without gate fusion. The circuit handles transport and free-slip reflection. The three tags are unchanged.
3. **CPU:** read and decode the statevector returned by Aer, check the phase bounds and conservation, and use the decoded populations as input for the next timestep.

This repeats 800 times. No NumPy wall permutation is used in `aer` mode. NumPy is still used for the classical model and encoding/decoding. Aer directly injects and extracts statevectors; those are simulator operations, not hardware state preparation and measurement. There are no physical QPU calls, no quantum speedup claim, and no implication that the full solver is quantum.

- `qlbm/multiphase_hybrid/aer_wall_streaming.py`: gate circuit, Aer execution, and per-step audit.
- `examples/two_phase_dam_break.py`: unchanged physical setup and the three selectable streaming modes.
- `report.json`: completed timesteps, Aer circuit execution count and versions.
- `aer_streaming_steps.csv`: one entry per successful circuit, with step index, execution time, and auxiliary-qubit leakage.
- `liquid_fraction.npz` and `history.csv`: computed snapshots and diagnostics.
- `tank_dam_break.gif`: animation from saved Aer-run frames only, without interpolation.

## Independent classical reference and comparison

```bash
python -m examples.two_phase_dam_break \
  --mode classical --steps 800 --gravity 0.00055 --phase-amplitude 0.68 \
  --save-every 10 --output qlbm-output/classical-reference
python -m examples.compare_dam_break_runs \
  qlbm-output/aer-dam-break qlbm-output/classical-reference
python -m pytest -q test/unit/multiphase_hybrid
```

The comparator checks all 800 circuit audit rows, the saved frame coordinates, front positions, and the full liquid-fraction arrays at every saved time. Agreement supports verification of the streaming implementation. It does not replace a separate OpenLB physics comparison.
