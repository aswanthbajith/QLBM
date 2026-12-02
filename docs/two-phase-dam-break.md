# Closed-tank 2D dam-break example

Source overlay for `aswanthbajith/QLBM`, branch
`integration/two-phase-hybrid`, base commit `759573b`. Extract into the root
of a clean checkout based on that branch. Only these files belong in the
commit:

| Path | Effect |
|---|---|
| `qlbm/multiphase_hybrid/model.py` | Adds optional spatial body acceleration; periodic defaults unchanged |
| `qlbm/multiphase_hybrid/walled.py` | Adds closed, free-slip wall reflection |
| `examples/two_phase_dam_break.py` | Runs the gravity-driven 2D demo and saves snapshots |
| `examples/render_dam_break_cross_section.py` | Renders flat 2D GIF directly from saved snapshots |
| `test/unit/multiphase_hybrid/test_walled_dam_break.py` | Checks wall reflection, no wraparound and phase conservation |
| `docs/two-phase-dam-break.md` | Reproduction and integration instructions |
| `qlbm/multiphase_hybrid/wall_streaming.py` | Adds reversible logical wall streaming and small gate synthesis |
| `test/unit/multiphase_hybrid/test_logical_wall_streaming.py` | Checks gate action and agreement with classical walls |
| `notebooks/01_Classical_2D_Dam_Break.ipynb` | Runs and visualizes the classical setup |
| `notebooks/02_Quantum_Wall_Streaming_Comparison.ipynb` | Shows gates and compares the same case |

Use the parent's Python environment (NumPy required; Pillow required for the
cross-section renderer). From the repository root:

```bash
PYTHONPATH=. python -m unittest discover -s test/unit/multiphase_hybrid -v
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python examples/two_phase_dam_break.py \
  --steps 800 --gravity 0.00055 --phase-amplitude 0.68 \
  --save-every 10 --output dam_break_long
python examples/render_dam_break_cross_section.py \
  --input dam_break_long/liquid_fraction.npz \
  --output dam_break_2D_vertical_cross_section.gif
```

The 48 × 24 case ran for 800 steps. The floor front moved from cell 12 to
cell 34. Max liquid volume drift was about 1.14e-13 in lattice area units.
The 81 animation frames are taken directly from the archived times.
The short-run defaults in the example are unchanged.

The slab begins immediately after a notional gate removal. The model
simulates length and height, not width. It uses free-slip impermeable
boundaries and a reduced effective density contrast. The walled example is
classical D2Q9, not quantum hardware or a validated water–air benchmark.

Inspect `git status --short` before committing. Do not stage
`dam_break_long/` or the generated GIF. This archive does not push or change
GitHub.

## Two-notebook comparison

Open the notebooks from this checkout in Jupyter or VS Code, using the
parent Python environment with NumPy and Matplotlib. Use the same step
count in both notebooks. Default: 160; set `STEPS` to 800 for the
longer case.

1. `notebooks/01_Classical_2D_Dam_Break.ipynb` runs the classical tank
   and plots the front. It saves the reference under
   `dam_break_notebook_outputs/`.
2. `notebooks/02_Quantum_Wall_Streaming_Comparison.ipynb` builds an
   explicit mixed-polarity MCX gate list for a 4×4 tank, checks its
   basis action, then simulates only the logical streaming map on the
   48×24 tank. It compares all saved liquid-fraction fields and the
   floor-front history with the same classical setup. The small
   Qiskit Statevector cell is optional.

`qlbm/multiphase_hybrid/wall_streaming.py` adds the logical streaming path.
`test/unit/multiphase_hybrid/test_logical_wall_streaming.py` tests the
gate list, padded addresses and signed populations, and a short coupled run.
Neither notebook uses a physical QPU. Collision, forces, state preparation
and feedback stay classical. Do not stage notebook-generated outputs.
