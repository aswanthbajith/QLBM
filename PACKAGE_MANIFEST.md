# Delivery copy contents

This standalone directory is a local executable source package assembled from
`/home/aswa/Downloads/QLBM-0.9.2-research`. It retains the full `qlbm/` Python
source tree, including parent QLBM modules and `qlbm/multiphase` algorithms.

Included additions and focused verification sources:

- `qlbm/multiphase/initialization.py` and `cli.py`: reproducible input and
  command-line runner for the D3Q19/D3Q7 solver.
- `examples/multiphase/dam_break.py` and `visualization/plot_state.py`.
- `test/unit/multiphase/d3q19_test.py` and the three D2Q9 unit-test modules.
- `README.md`, `TWO_PHASE_QLBM.md`, the parent license/citation/security files,
  project metadata, and a delivery-oriented `.gitignore`.

Not copied into this delivery directory: Git history, milestone-by-milestone
development folders, experiment logs and result archives, raw benchmark arrays,
checkpoints, generated plots, virtual environments, caches, downloaded wheels,
notebooks, and temporary debugging scripts. Nothing was deleted from either
source checkout, and this package contains no physical-hardware results.
