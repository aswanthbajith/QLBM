# QLBM two-phase research executable

This local package contains the QCFD-Lab QLBM source tree and the developed
two-phase solvers. Its primary path is the reversible, signed-population
D3Q19/D3Q7 solver in `qlbm/multiphase`. A separate periodic D2Q9 phase-field
solver is included as an experimental alternative.

## Install and run

Use Python 3.12 or 3.13. The existing project extras install the parent QLBM
CPU stack and Numba needed by the multiphase register simulator:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[cpu,multiphase,viz]'
qlbm-two-phase --shape 2 2 2 --steps 1 --output /tmp/qlbm-two-phase.npz
python visualization/plot_state.py /tmp/qlbm-two-phase.npz \
  --output /tmp/qlbm-two-phase.png
```

The default case is intentionally small. Main-solver dimensions must be powers
of two, each at least 2, and are ordered `(z, y, x)`. Increase `--steps` and
the grid size only after checking memory and runtime. `--precision` accepts 32,
40 or 48 fractional bits. The saved NPZ contains the initial and final
populations, phase-fraction fields, and a JSON metadata record.

For a source-tree invocation without installing the entry point:

```bash
python examples/multiphase/dam_break.py --shape 2 2 2 --steps 1 \
  --output /tmp/qlbm-two-phase.npz
```

## What the primary solver does

At every site, 19 signed populations represent hydrodynamic pressure and 7
represent the phase fraction. `qlbm.multiphase.evolve` quantizes the input once,
compiles a coupled reversible timestep, applies its gate sequence with the
bit-packed classical simulator, and decodes the final populations or a selected
endpoint observable. `Physics`, `build`, `quantize`, and `evolve` are the public
entry points. `qcfd.py` supplies the Qiskit/QCFD-Lab circuit wrappers.

The package keeps the parent framework source under `qlbm/`; only the final
solver code and a focused regression set are included. `PACKAGE_MANIFEST.md`
lists the included files and what was left out of this delivery copy.

## Execution and scientific scope

The CLI and Python `evolve()` path are classical bit-packed simulations of
compiled reversible operations. The optional Qiskit circuit structures are
logical circuits. Neither path submits a physical QPU job or demonstrates
hardware performance or quantum advantage.

The CLI's default `Physics.primary_validation()` preset has zero surface
tension, so it is a compact execution/conservation example. It does not claim
validated capillary balance, high-density stability, grid convergence, or a
physical dam-break benchmark. The D2Q9 solver has separate periodic boundary
conditions and remains experimental; its limitations are described in
`qlbm/multiphase/d2q9/README.md`.

## Tests

```bash
python -m pytest -q test/unit/multiphase
```

The D3Q19 test checks input quantization and finite one-step population and
phase-volume invariants. It is an invariant regression, not an independent
classical-physics oracle. The D2Q9 tests include a separate scalar reference.
