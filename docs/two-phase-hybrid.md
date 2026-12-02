# QLBM two-phase hybrid integration overlay

This folder contains only the developed source needed to add the latest
periodic D2Q9 two-phase hybrid solver to the existing QCFD-Lab qlbm
repository. It is an additive package: merge its qlbm/multiphase_hybrid/
directory into the parent repository. It does not replace the existing
qlbm.multiphase reversible D3Q19/D3Q7 implementation or alter the original
QLBM algorithms.

## Contents

- qlbm/multiphase_hybrid/model.py — complete D2Q9 two-distribution
  Cahn–Hilliard/BGK timestep, variable density and viscosity, force terms,
  periodic streaming, diagnostics, and optional phase-bound/profile policies.
- streaming.py — signed-population encoding and reversible periodic D2Q9
  streaming permutation.
- qiskit_hybrid.py and qiskit_circuit.py — optional ideal Qiskit Statevector
  sampling and state-preparation/stream circuit construction.
- component.py — exposes the streaming circuit through the parent
  QuantumComponent interface.
- runner.py — explicit classical, exact-logical, and Qiskit-sampled modes,
  plus independent-reference comparison.
- reference.py — scalar-loop implementation of the same discrete update
  for small-grid implementation checks.
- examples/two_phase_periodic.py — runnable periodic capillary-relaxation
  example. It writes a short summary to stdout and no result files.

## Integrate into the parent repository

From the parent QLBM repository root, copy the qlbm/multiphase_hybrid
directory from this overlay into qlbm/. The parent pyproject.toml
already discovers qlbm.* packages, so no change to the root initializer,
package metadata, or existing algorithm registrations is required.

Then install the parent project in its normal environment. NumPy is already a
parent dependency; Qiskit is imported only by the optional circuit adapter and
sampled mode.

    python -m pip install -e .

Use it from the parent root:

    from qlbm.multiphase_hybrid import LBMParameters, initialize, run_solver

The parent-native circuit component can be inspected or composed like other
QCFD-Lab components:

    from qlbm.multiphase_hybrid import TwoPhasePeriodicStreamingOperator

    streamer = TwoPhasePeriodicStreamingOperator((16, 16))
    print(streamer.width(), streamer.size())

## Run the included case

From the parent repository root after copying the package:

    python examples/two_phase_periodic.py --mode classical --grid 64 --steps 200

The other modes are:

    python examples/two_phase_periodic.py --mode logical_exact --grid 64 --steps 200

The Qiskit-sampled mode is an ideal simulator path. It samples a statevector,
decodes populations, and applies classical feedback. No mode in this package
submits a physical QPU job. The exact-logical mode uses NumPy amplitude arrays
and a reversible logical streaming permutation; it does not run Qiskit gates.
The Qiskit-sampled API is available for suitable small-grid cases; the included
64x64 capillary example is intended for classical or exact-logical execution.

## Scientific scope

The implemented kinetic solver is periodic, low-Mach D2Q9. It is a runnable
research implementation for the parameter and grid envelope recorded in the
source branch. The current 64x64 capillary example uses nominal material
densities 1 and 0.0012, but its phase amplitude 0.99 gives an effective
initial density contrast of about 160.6:1. Near-pure effective ~800:1 dynamic
capillary behavior remains unvalidated and has documented failures.

There are no wall/wetting boundary conditions or validated dam-break
benchmark in this implementation. The continuum NSCH reference backend from
the research branch is intentionally omitted: it is not part of this kinetic
QLBM extension. The parent reversible D3Q19/D3Q7 code remains available as a
separate implementation.

This overlay is based on the source at
research/two-phase-qlbm-solver, head f0dd529 (2026-12-02). No development
notebooks, saved fields, animations, test logs, or historical milestone folders
are included.

## Normalization regression

The 64×64 exact-logical path checks the norm using a pairwise sum of squared
real amplitudes instead of a complex BLAS dot product. The tolerance and
encoded populations are unchanged. Run the three-step regression from the
parent repository root with:

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m unittest discover -s test/unit/multiphase_hybrid -v
