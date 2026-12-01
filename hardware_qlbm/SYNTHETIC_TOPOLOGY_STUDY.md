# Synthetic topology sensitivity for D1Q3 transport

## Purpose and method

The IBM Runtime account was unavailable, so no real backend `Target` or coupling graph could be inspected. This study measures how the existing five-qubit circuit family changes under simple abstract connectivity assumptions. It compiles the complete state-preparation, uninterrupted periodic-streaming, and terminal-measurement circuits for all three population profiles and zero through three streaming steps.

The 144 compiled circuits cover two preparation variants, two hand-defined five-node graphs (`line5` and `ring5`), and three starting-layout methods (identity, a hand-mapped position/velocity adjacency, and Qiskit SABRE layout). All use the generic `rz/sx/x/cx` basis, optimization level 2, and transpiler seed 17. Each emitted two-qubit gate is checked against its graph. Statevector probabilities are compared with the logical reference after reordering output probabilities with `TranspileLayout.final_index_layout()`.

Context7 resolved `/qiskit/qiskit` and returned the current Qiskit transpilation/layout documentation; it did not have a version-specific index for the locally installed Qiskit 2.6.2. The API behavior was therefore also checked by running these compilations and tests against the local 2.6.2 environment. Context7's guidance describes SABRE as a heuristic layout method and the layout metadata as tracking input-to-output qubit permutations. See [Qiskit's transpiler stages](https://quantum.cloud.ibm.com/docs/en/qiskit/transpiler-stages) and [representing quantum computers](https://quantum.cloud.ibm.com/docs/en/qiskit/represent-quantum-computers).

## Results

The maximum aligned ideal-state probability error across all 144 circuits was `4.33e-14`. Mean counts below are over the 12 transport cases for each preparation/topology/layout row. `CX delta` is the final CX-count difference from the same circuit's unconstrained generic compilation; it is a compiler-output delta and not a literal SWAP count.

| Synthetic graph | Layout | Existing multiplexed-Ry mean CX (delta) | Known-state StatePreparation mean CX (delta) | Maximum depth, existing / StatePreparation |
|---|---|---:|---:|---:|
| Line | Identity | 694.50 (+274.50) | 85.50 (+41.50) | 1576 / 239 |
| Line | Position/velocity adjacent | 696.50 (+276.50) | 93.00 (+49.00) | 1579 / 236 |
| Line | SABRE automatic | 693.25 (+273.25) | 86.00 (+42.00) | 1511 / 239 |
| Ring | Identity | 698.00 (+278.00) | 77.00 (+33.00) | 1573 / 232 |
| Ring | Position/velocity adjacent | 700.00 (+280.00) | 80.00 (+36.00) | 1576 / 240 |
| Ring | SABRE automatic | 692.50 (+272.50) | 75.50 (+31.50) | 1574 / 234 |

The hand-mapped adjacency layout did not reduce mean CX count in either graph. SABRE made small improvements over identity in some groups, but the selected layout and costs depend on the assumed graph and circuit family. The known-state preparation retained a substantially lower mean CX count in all six groups, with an 87.7% to 89.1% mean reduction relative to the existing preparation. It still assumes that the initial amplitudes are classically known.

## Scope limits

These are synthetic connectivity experiments, not backend-native costs. The graphs do not model IBM qubit count, directed operation availability, heterogeneous native gates, calibration, crosstalk, noise, readout, scheduling, queue, shot limits, or costs. The reported initial mappings are graph indices only. No physical qubit mapping, QPU job, physical measurement, noisy simulation, postselection, or advantage claim is present. A real device comparison requires an authorized backend `Target`; Qiskit documentation recommends using a `Target` to represent heterogeneous hardware constraints instead of treating a separate basis list and coupling graph as a complete device description.

The full per-circuit report and transpiled QPY circuits are saved at `increment_results/topology_compile/topology-proxy-20261202-final-sabre/`. The earlier 96-circuit two-layout pilot is retained in the adjacent `topology-proxy-20261202-final/` directory and marked superseded by this expanded report.
