# Synthetic topology study for 8×8 signed D2Q9 streaming

## Setup

This study compiles the 12-qubit 8×8 logical periodic streamer against three
synthetic bidirectional coupling graphs: a 12-node line, a 12-node ring, and a
3×4 grid. It compares identity, hand-paired, and Qiskit SABRE layouts. Each
source circuit contains the logical streamer and a 12-rotation product-state
probe so that output probabilities can be checked after routing. The probe is
not the L1-normalized D2Q9 population state and does not measure population
state-preparation cost.

The local run used Qiskit 2.6.2, NumPy 2.5.5, basis gates `rz/sx/x/cx`,
optimization level 2, and transpiler seed 17. These version-specific
`transpile`, `CouplingMap`, and layout APIs follow the
[Qiskit 2.6.2 transpilation example](https://github.com/Qiskit/qiskit/blob/2.6.2/README.md)
and [transpiler layout documentation](https://github.com/Qiskit/qiskit/blob/2.6.2/docs/cdoc/qk-transpile-layout.rst).

Every emitted two-qubit gate was checked against the selected graph. The
final transpiler layout was applied when aligning output probabilities with
the NumPy logical-gate statevector result. Independent coordinate-map tests
for the streaming permutation are recorded separately. All nine routes passed
the `2e-8` maximum absolute probability-error threshold; the largest measured
error was `1.67e-16`. The unconstrained generic baseline was 160 CX gates and
depth 304, including the 12-rotation probe.

## Routed cost

| Synthetic graph | Layout | CX gates | Depth | Total gates |
|---|---|---:|---:|---:|
| Line12 | Identity | 380 | 669 | 1,129 |
| Line12 | Axis-paired | 358 | 612 | 1,049 |
| Line12 | SABRE | 293 | 599 | 1,039 |
| Ring12 | Identity | 362 | 658 | 1,114 |
| Ring12 | Axis-paired | 345 | 603 | 1,035 |
| Ring12 | SABRE | 298 | 602 | 1,035 |
| Grid3×4 | Identity | 307 | 448 | 737 |
| Grid3×4 | Axis-paired | 281 | 434 | 731 |
| Grid3×4 | SABRE | 244 | 453 | 730 |

The grid3×4 SABRE route has the lowest CX count; the axis-paired grid route
has the lowest depth. These numbers include the product-state probe and
streaming circuit. They do not isolate the streaming increment or report a
literal SWAP count.

## Limits and reproduction

The graphs are synthetic and do not represent a device. The compile excludes
population `StatePreparation`, classical collision and force evaluation,
phase measurement reconstruction, readout, noise, calibration, scheduling,
crosstalk, queue time, and physical latency. No backend target, QPU job, or
physical measurement was used. This is a compilation experiment, not evidence
of a complete hardware timestep or quantum advantage.

Reproduce the run and focused checks with:

```sh
/home/aswa/.venvs/qlbm-quantum-20261201/bin/python two_phase_qiskit_scaled_topology_validation.py
/home/aswa/.venvs/qlbm-quantum-20261201/bin/python -m unittest test_two_phase_qiskit_scaled_topology_validation.py -v
```

The recorded circuits, aligned probabilities, and JSON report are in
`increment_results/two_phase_qiskit_scaled_topology/two-phase-qiskit-scaled-topology-20261202T081514Z/`.
