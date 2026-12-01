# Compact encoding and circuit resource accounting

## Register comparison

The 48-bit reference is explicitly modeled as two fixed-point bits for each of the 24 D1Q3 populations in four cells (`4 cells × 3 directions × 2 phases`). This is a register-width comparator. Two bits per population cannot represent arbitrary floating populations at the precision used by the simulations, so the bit widths are not an equivalent-precision benchmark.

The compact D1Q3 register uses `ceil(log2(L)) + 2 direction + 1 phase` qubits for `L` periodic cells. D2Q9 uses `2*ceil(log2(L)) + 4 direction + 1 phase` qubits for an `L×L` grid. Collision-environment and streaming-work qubits are reported separately.

| Case | Valid population values | Two-bit register width | Compact system register |
|---|---:|---:|---:|
| D1Q3, 4 cells | 24 | 48 bits | 5 qubits |
| D1Q3, 8 cells | 48 | 96 bits | 6 qubits |
| D2Q9, 4×4 | 288 | 576 bits | 9 qubits |
| D2Q9, 8×8 | 1,152 | 2,304 bits | 11 qubits |
| D1Q3, 16 cells (theoretical) | 96 | 192 bits | 7 qubits |
| D1Q3, 32 cells (theoretical) | 192 | 384 bits | 8 qubits |
| D2Q9, 16×16 (theoretical) | 4,608 | 9,216 bits | 13 qubits |
| D2Q9, 32×32 (theoretical) | 18,432 | 36,864 bits | 15 qubits |

The compact column is the state-address register only. It excludes circuit ancillas, measurement and readout, state preparation, classical target calculation, postprocessing, and hardware routing. The theoretical rows do not have implemented streaming, collision, boundary, or forcing circuits. Their state-preparation gate-list lengths use the generic binary-tree preparation on the named positive profiles, without statevector execution or native transpilation.

## Locally implemented whole-step costs

The recorded four-cell D1Q3 nonuniform one-step circuit uses 5 population qubits plus 2 collision-environment qubits. It has 23 preparation gates, 23 channel-dilation gates, four periodic-streaming gates, and seven terminal measurement bits. The separate 128-case collision sweep observed as many as 26 collision gates for other inputs; that maximum is not combined with the nonuniform circuit's other component maxima. The five-qubit transport suite contains no collision and measures only the five population qubits.

The first 4×4 D2Q9 reduced-proxy step uses 9 population qubits, 4 collision-environment qubits, and 4 streaming-work qubits: 17 total. It has 233 preparation gates, 88 collision-channel gates, and 42 full-link streaming/boundary gates. Reading every register uses 17 measurement bits. The collision target, forcing/recoloring values, phase-mass scales, and preparation angles are computed classically; these calculations are not included in the gate counts.

The 48-bit comparison and larger register cases are not circuit-cost comparisons. Native two-qubit decomposition, routing, readout error, shot time, postselection/retries, and classical wall-clock cost have not been measured. Exact local simulations use no postselection. Sampling requirements for high-contrast phase reconstruction are reported separately in `increment_results/qpu_transport/validation.json`.

## Reproduction

```sh
python3 -m unittest discover -s . -p 'test_resource_accounting.py' -v
python3 resource_accounting.py
```

The script writes JSON and CSV tables under `increment_results/resource_accounting/`, refusing to overwrite a nonempty output directory. Register-width estimates alone do not establish practical quantum advantage.
