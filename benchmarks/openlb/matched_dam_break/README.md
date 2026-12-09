# Matched OpenLB / Aer dam-break benchmark

This standalone benchmark compares the Aer statevector streaming path at QLBM
commit `1c08a12b0393fdf5ea107b6c6e52f4373afa27ca` with a separate native
OpenLB C++ implementation. OpenLB is not vendored, and no QLBM solver code is
changed. The two codes share the stated initial field and nominal parameters;
their discrete phase collisions, forcing and equilibria are different, so this
is cross-code verification rather than exact solver parity or validation
against physical measurements.

## Matched input contract

All values use lattice units with `dx = dt = 1`.

| Quantity | Value |
|---|---|
| Lattice and domain | D2Q9, 48 × 24 fluid nodes, 800 steps |
| Initial velocity | Zero |
| Initial liquid fraction | `c(x,y) = (1 + 0.68 tanh(min(11.5 - x, 14.5 - y)/2))/2`, zero-based `x,y` |
| Gas and liquid densities | 0.25 and 1.0; mixture `rho = 0.25 + 0.75 c` |
| Kinematic viscosity | 0.09 in both fluids; OpenLB momentum relaxation time 0.77 |
| Gravity | `(0, -0.00055)` |
| Walls | Closed, free-slip/specular on all sides; mirrored scalar halos |
| Interface parameters | QLBM bulk/gradient energies 0.001/0.002; OpenLB nominal width 4 and surface tension 1/750 by continuum coefficient mapping |
| Mobility | QLBM `M_phi = 1e-6`; leading-order OpenLB `M_c = 2.5e-7`, phase relaxation time 0.8, coefficient `2.5e-6` |

The OpenLB case checks interior, wall and corner streaming links before the
simulation. Its CSV contains steps 0, 1, 2 and every 10th step through 800.
The Aer run writes the 81 shared snapshots at steps 0, 10, ..., 800. The
comparison requires the initial phase fields, zero OpenLB initial velocity and
the density mixture law to agree within absolute tolerance `1e-12`. It also
checks one ordered Aer circuit-audit row per step and auxiliary-qubit
probability at most `1e-14`.

Front position is the rightmost one-based column with `c > 0.5` in at least
one of the bottom three rows. The comparison preserves raw fields; it does not
clip or rescale them. OpenLB pressure and QLBM pressure are not pointwise
equivalent. The report includes phase-sum drift and OpenLB overshoot. For the
audited base, the reference expectation is final fronts Aer=34 and OpenLB=33,
maximum front gap one cell, and final liquid-fraction RMSE near 0.03023. A
different observation is reported as measured; physics must not be tuned to
force agreement.

## Build and run on Linux

Prerequisites: Git, GNU Make, GCC 12+ with C++20 support, Python 3.12+, and the
Python dependencies from the QLBM `cpu` and `dev` extras. Keep the OpenLB
checkout and all run outputs outside the QLBM source tree.

Set these paths to a fresh QLBM checkout of this branch and a new output
directory:

```bash
export QLBM_ROOT="$HOME/Downloads/QLBM-OpenLB-Matched-Work"
export OPENLB_ROOT="$HOME/Downloads/OpenLB-ce15606"
export RUN_DIR="$HOME/Downloads/openlb-matched-dam-break-runs"
mkdir -p "$RUN_DIR"
```

Clone OpenLB separately and check out the pinned official revision:

```bash
git clone https://gitlab.com/openlb/release.git "$OPENLB_ROOT"
git -C "$OPENLB_ROOT" checkout --detach ce15606cec50a49a8bd56308038567f21d1adfd7
test "$(git -C "$OPENLB_ROOT" rev-parse HEAD)" = ce15606cec50a49a8bd56308038567f21d1adfd7
```

Copy only this case into OpenLB's example tree, use the repository's portable
single-CPU build configuration, and compile. The case Makefile refuses to build
against any other OpenLB commit.

```bash
cp -r "$QLBM_ROOT/benchmarks/openlb/matched_dam_break/aerDamBreak2d" \
  "$OPENLB_ROOT/examples/multiComponent/"
cp "$OPENLB_ROOT/config.git.mk" "$OPENLB_ROOT/config.mk"
sed -i 's/-O3 -Wall -march=native -mtune=native/-O1 -Wall/' "$OPENLB_ROOT/config.mk"
(
  cd "$OPENLB_ROOT/examples/multiComponent/aerDamBreak2d"
  make -j2
  ./aerDamBreak2d 800 "$RUN_DIR/openlb_fields.csv" matched \
    > "$RUN_DIR/openlb.log" 2>&1
)
```

Run the Aer mode independently from this QLBM branch. Create a local Python
environment outside the tracked source tree and pin the simulator versions
used for the audited base run:

```bash
python3.12 -m venv "$RUN_DIR/qlbm-venv"
PYTHON="$RUN_DIR/qlbm-venv/bin/python"
"$PYTHON" -m pip install -e "$QLBM_ROOT[cpu,dev]" \
  'qiskit==2.1.0' 'qiskit-aer==0.18.4'
cd "$QLBM_ROOT"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PYTHON" -m pytest -q -p no:cacheprovider test/unit/multiphase_hybrid
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PYTHON" -m examples.two_phase_dam_break \
  --mode aer --steps 800 --gravity 0.00055 --phase-amplitude 0.68 \
  --save-every 10 --output "$RUN_DIR/aer" --progress
python benchmarks/openlb/matched_dam_break/compare.py \
  "$RUN_DIR/openlb_fields.csv" "$RUN_DIR/aer" "$RUN_DIR/comparison"
python benchmarks/openlb/matched_dam_break/plot_comparison.py \
  "$RUN_DIR/openlb_fields.csv" "$RUN_DIR/aer" "$RUN_DIR/comparison"
```

The OpenLB execution performs the case's wall and corner checks at startup.
Use a new empty `RUN_DIR` for each reproduction. Generated CSV, NPZ, JSON, log
and PNG files are run outputs and do not belong in this benchmark source
directory.

## Solver differences and licensing

The Aer path keeps QLBM's D2Q9 phase-field update and uses a 19-qubit Qiskit
Aer CPU statevector circuit for every streaming step. It verifies the returned
statevector and feeds the decoded state into the next classical collision.
OpenLB uses its coupled well-balanced Cahn–Hilliard implementation and native
OpenLB streaming with explicit specular boundary links. The phase-sum drift
and small values outside `[0,1]` are observed OpenLB outcomes, not corrected
data. Neither run is a physical QPU result or a quantum-speedup measurement.

The C++ case is a GPL-2.0-or-later derivative of OpenLB's `contactAngle2d`
example. See [attribution and license notes](ATTRIBUTION.md) and
`OPENLB_LICENSE.txt`. No OpenLB library sources or binaries are included.
