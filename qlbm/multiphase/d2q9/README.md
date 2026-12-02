# Experimental two-phase D2Q9 solver

This package is an isolated 2D periodic phase-field LBM alternative to the
project's D3Q19/D3Q7 reversible solver in `qlbm.multiphase`. It is not a
replacement for that implementation and does not change its APIs.

The solver evolves two D2Q9 distributions: a pressure-based hydrodynamic
distribution and a Cahn-Hilliard order-parameter distribution. It implements
variable density and viscosity, BGK collision, capillary stress, and periodic
streaming. High-density-ratio stability, wall wetting, and general dam-break
accuracy are not established.

## Execution modes

```python
import numpy as np

from qlbm.multiphase.d2q9 import LBMParameters, initialize, run_solver

y, x = np.indices((4, 4), dtype=float)
phase = 0.2 + 0.02 * np.cos(np.pi * x / 2) * np.sin(np.pi * y / 2)
velocity = np.zeros((4, 4, 2))
initial = initialize(phase, velocity, pressure=0.0, params=LBMParameters())

result = run_solver(initial, steps=4, mode="classical")
```

`mode="logical_exact"` applies classical collision/forces, the exact logical
signed-population streaming permutation, and exact decode using NumPy. It is
not a quantum-circuit simulation.

`mode="qiskit_sampled"` uses Qiskit's ideal Statevector simulator for known
state preparation, logical streaming, and finite-shot sampling; decoded samples
feed the next classical collision step. Collision, force evaluation, state
preparation input, decode, and global moment reconciliation remain classical.
No noise model, backend, or physical QPU is used. Importing the package does not
require Qiskit; this mode requires its Qiskit dependencies at runtime.

The runnable independent scalar reference is available through
`run_independent_reference`. Targeted regression tests are in
`test/unit/multiphase/d2q9/`. They check the solver against the scalar oracle,
streaming permutation/reversibility, conservation invariants, and execution
mode reporting.

## Source and license

This isolated implementation is adapted from the two-phase solver in the
[`research/two-phase-qlbm-solver` branch](https://github.com/aswanthbajith/QLBM/tree/research/two-phase-qlbm-solver).
It is distributed under the project's Mozilla Public License 2.0; see the
repository-level `LICENSE` file.
