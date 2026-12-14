# Gate preparation and measured feedback

Branch `research/gate-preparation-measured-feedback` extends the OpenLB comparison snapshot `1cb7ed84e60c475a8e9c82689d7054e7d919059a`. The new entry point runs the original 48 × 24 D2Q9 tank for 800 steps with gravity 0.00055, phase amplitude 0.68, specular walls and a frame every ten steps. The existing classical, phase-tagged, Aer and OpenLB commands remain available.

## On Ubuntu

From this repository root, use Python 3.12 with the following commands. For an existing compatible environment, activate it and install the dependencies in that environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cpu]' matplotlib pillow jupyterlab pytest
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q test/unit/multiphase_hybrid
python -m examples.measured_dam_break --output qlbm-output/my-measured-run
```

For Jupyter, run `python -m jupyterlab` and open `notebooks/09_Measured_Feedback_Dam_Break.ipynb`. The notebook opens the supplied results in `qlbm-output/measured-feedback` if present. Set a new output directory to recompute. The CLI refuses to overwrite a directory. Only a complete run publishes results.

## What executes

1. The existing solver calculates collision and gravity. The existing phase encoder forms signed flow, gas and liquid weights and a classical normalization scale.
2. On each step Python derives 262,143 angle entries from a binary tree of weight sums. One RY and 17 uniformly controlled RY gates prepare the 18 data qubits from zero. The angle for a prefix with child masses a and b is twice atan2(sqrt(b), sqrt(a)). The table includes zeros for empty branches. This logical gate count excludes decomposition and routing.
3. The existing Qiskit X, CX and multi-controlled X wall circuit acts on the addresses with one clean auxiliary. The circuit ends with 19 measurements. The sign and two channel bits are carried unchanged.
4. The built-in CPU sampler exploits the specific structure of these gates. A fresh target bit splits each prefix count by a binomial draw with probability sin²(angle/2). Subsequent gates only permute basis labels, so the sampler can commute final sampling through the permutation. It compiles the Qiskit wall gates once and checks valid address closure and auxiliary reset. The result has the ideal terminal measurement distribution up to floating-point and random-generator precision. This shortcut would be invalid for general circuits that mix populated branches and produce interference.
5. The decoder uses scale × (positive counts − negative counts) / shots. It subtracts the gas channel from the liquid channel to recover phase. For each of flow and phase, it subtracts the measured global excess over the post-collision sum, divided equally over sites and weighted by D2Q9 direction weights. This numerical projection adds zero momentum. The complementary phase channels are reconstructed from the projected phase. The measured spatial distribution drives the next collision. The independent mirrored-wall reference contributes only diagnostics.

## Scope and reproducibility

The measured path uses a specialized CPU simulator. It never injects or extracts a full simulator statevector. It does use classical arrays for gate synthesis, grouped sampling, collision, gravity, reconstruction and output. The original Aer reference path retains direct statevector access.

The default seed is 20261214. The default 100,000,000,000,000 ideal shots per step are sampled in groups. The 800 steps represent 80 quadrillion shots. This is a numerical accuracy setting with no demonstrated hardware feasibility or speedup. Smaller budgets can introduce large errors, including unstable feedback. Change `--shots` or `--seed` only with a fresh output directory.

To connect a separate measurement implementation, instantiate `MeasuredStreamer(shots, seed, count_provider=provider)`. The callback receives the full measured Qiskit circuit and requested shot count and must return a histogram with one 19-bit key per outcome, q18 on the left. It is responsible for backend compilation and execution. Missing shots, auxiliary leakage, invalid addresses and unused channels cause a hard failure. Physical device noise and provider-specific limits remain outside the included run.

## Outputs and interpretation

- `history.csv` records 801 states including step zero, front position, maximum Mach number, volume drift, liquid-fraction RMSE and worst population errors against the independent trajectory.
- `readout.csv` records 800 sampling updates. Inspect raw phase and flow sum errors and gas/liquid complement error before interpreting corrected conservation.
- `liquid_fraction.npz` and `tank_dam_break.gif` contain 81 computed frames.
- `report.json` records the software versions, seed, shot count and summary.
- The separate original Aer audit can be reproduced with `python -m examples.audit_aer_dam_break --steps 800 --output audit-800`.

The reference and sampled models share the physical kernel. Agreement tests numerical transport and feedback. Independent experimental validation of real air and water would require separate evidence.
