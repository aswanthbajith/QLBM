# Synthetic topology study for signed D2Q9 streaming

## Question and setup

This study checks how the 10-qubit, 4x4 signed two-distribution D2Q9 circuit
changes under routing constraints. It starts from one classically computed
post-collision state, prepares its amplitudes with Qiskit `StatePreparation`,
and appends the eight-operation logical periodic streamer. It separately
compiles preparation alone and preparation plus streaming.

The locally installed Qiskit 2.6.2 transpiler used `rz/sx/x/cx`, optimization
level 2, and seed 17. The source compiled 18 synthetic circuits: preparation
alone and preparation plus streaming, each under three ten-node bidirectional
graphs and three layout choices. The graphs are `line10`, `ring10`, and a
`grid2x5`; layouts are identity, a hand-paired axis layout, and Qiskit SABRE.
The hand-paired layout places each axis's direction and position bits next to
one another.

The `transpile` and `CouplingMap` usage follows the Qiskit 2.6.2
[transpilation example](https://github.com/Qiskit/qiskit/blob/2.6.2/README.md);
the exact local package version is also recorded in the JSON report.

Every routed two-qubit instruction was checked against its selected graph.
Computational-basis probabilities were reordered through the transpiler's
final layout and compared with the logical reference. All 18 circuits passed
the `2e-8` maximum absolute probability-error gate; the observed maximum was
`1.2701e-8`. The QPY circuits contain no measurement instructions. A full
terminal measurement would read 10 classical bits per shot.

## Routed cost results

The unconstrained generic-basis baseline for this known state used 1,008 CX
gates for preparation and 1,084 CX for preparation plus streaming. The
connectivity-constrained results are:

| Synthetic graph | Layout | Preparation CX | Preparation + streaming CX | Combined depth | Combined CX delta vs generic |
|---|---|---:|---:|---:|---:|
| Line10 | Identity | 1,936 | 2,144 | 7,468 | +1,060 |
| Line10 | Axis-paired | 1,962 | 2,154 | 7,375 | +1,070 |
| Line10 | SABRE | 1,940 | 2,132 | 7,379 | +1,048 |
| Ring10 | Identity | 1,936 | 2,082 | 7,322 | +998 |
| Ring10 | Axis-paired | 1,956 | 2,102 | 7,337 | +1,018 |
| Ring10 | SABRE | 1,940 | 2,082 | 7,311 | +998 |
| Grid2x5 | Identity | 1,518 | 1,669 | 6,680 | +585 |
| Grid2x5 | Axis-paired | 1,588 | 1,726 | 6,740 | +642 |
| Grid2x5 | SABRE | 1,498 | 1,668 | 6,673 | +584 |

The 2x5 grid gave the lowest compiled CX count. For this circuit and compiler
configuration, SABRE improved the identity result by only one CX on that
graph; the hand-paired layout was more expensive. Line and ring routing added
substantial compiler overhead. The reported CX delta is the difference between
separately transpiled circuits. It is not a literal SWAP count and does not
isolate the streaming block's cost.

## Resource and execution limits

State preparation uses a known classical population vector; these counts do
not give a scalable general state-loading algorithm. Collision, capillary
force and chemical-potential evaluation, measurement reconstruction, and
finite-shot moment corrections remain classical. The optional global
phase-bound projection adds nonlocal classical work when enabled. The study
does not model native device targets, directed or heterogeneous instructions,
calibration, noise, readout error, scheduling, crosstalk, queue time, or
physical device latency. No backend target, account, QPU job, physical
measurement, or quantum advantage is represented.

Reproduce the study in the documented optional SDK environment with
`python3 two_phase_qiskit_topology_validation.py`. The saved per-circuit report,
probabilities, and routed QPY circuits are in
`increment_results/two_phase_qiskit_topology/two-phase-qiskit-topology-20261202T072901Z/`.
The focused optional test command is
`python3 -m unittest test_two_phase_qiskit_topology_validation.py -v`.
