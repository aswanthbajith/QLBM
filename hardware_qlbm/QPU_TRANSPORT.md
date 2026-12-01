# Five-qubit D1Q3 transport suite

## Scope

`qpu_transport.py` creates twelve five-qubit circuits: three mixed-phase population profiles, each measured at zero, one, two, and three consecutive periodic-streaming steps. The circuit has four qubits for position and D1Q3 direction plus one phase qubit. It includes state preparation, streaming, and terminal measurement; it does not include collision or feedback between time steps. Each step count is a separate circuit prepared from the same initial physical field.

The scenarios use physical phase masses `(1, 1)`, `(10, 1)`, and `(1000, 1.2)`. The last is a high-contrast encoding test, not a calibrated water/air parameter set. A fixed positive non-equilibrium profile is normalized independently within each phase, then scaled to those masses. Every cell, valid velocity, and phase has nonzero initial population.

## Encoding and reference

The address is `8*x + 2*v + p`, with `q0=phase`, `q1:q2=velocity`, and `q3:q4=position`. Velocity codes are rest `0`, left `1`, right `2`, and invalid `3`. The stream reference moves valid direction `v` by `(0, -1, +1)` cells modulo four. Invalid velocity codes remain unchanged.

For physical populations `f[x,v,p]` and known phase mass `M[p]`, state preparation uses

`P[x,v,p] = f[x,v,p] / (2*M[p])`.

This gives each nonempty phase quantum probability `1/2` regardless of the physical mass ratio. Reconstruction multiplies measured valid probabilities by `2*M[p]`; it does not renormalize away invalid-state leakage. Balanced encoding therefore depends on known phase masses and does not establish physical mass conservation.

The classical reference is an independent coordinate-index implementation in `qpu_transport.py`. The check covers all 32 five-qubit basis states, including all eight invalid direction states; inverse application of the one-step gate list; four-step return on the periodic ring; and one seeded complex superposition over all 24 valid states at each requested step count.

## Local reproduction

From `hardware_qlbm/`:

```sh
python3 -m unittest discover -s . -p 'test_qpu_transport.py' -v
python3 qpu_transport.py
```

The offline exporter writes `logical_circuits.json`, `transport_dataset.npz`, `validation.csv`, `validation.json`, twelve point-data VTI files, and `vti/series.pvd` under `increment_results/qpu_transport/`. The VTI frames are generated directly from the saved NPZ fields; they contain the four recorded integer steps per scenario and no interpolated frames. Repeated default runs choose a new timestamped directory. An explicit `--out` that points to a nonempty directory is rejected rather than overwritten. The NPZ contains the physical populations, balanced quantum probabilities, independent classical probabilities, phase scales, and step labels.

The logical resource report counts state-preparation and controlled-X gates and gives a logical ASAP depth. It records five final measurement bits separately. These values exclude native decomposition, connectivity routing, readout error, and queue or execution costs.

## Sampling design

At a total of 8,192 shots, ordinary total-mass normalization of the `1000:1.2` case would produce about 9.82 expected gas counts. Its pointwise 95% Wilson interval around that expected probability is approximately `[0.000648, 0.002217]`. Phase-balanced encoding instead gives about 4,096 expected samples per phase; the interval for a phase probability of `0.5` is approximately `[0.48918, 0.51082]`.

Using pointwise Wilson intervals, the recorded estimate for a 5% relative half-width is 1,344,430 shots with natural total-mass phase probability and 1,533 shots with balanced probability. This calculation assumes the phase masses used for decoding are known. It quantifies sampling only; it is not evidence of quantum advantage.

## Raw-count analysis

`analyze_counts` preserves the full shot count, including invalid direction outcomes. It reports invalid-state leakage, TVD, squared Bhattacharyya fidelity, phase mass estimates with pointwise Wilson intervals, and each phase's momentum and total mixture momentum against the independent classical reference. Decoding uses the externally supplied phase-mass scales and does not renormalize away invalid outcomes.

Momentum intervals use a pointwise normal approximation with the empirical multinomial variance of each per-shot physical-momentum score. They are sampling diagnostics, are not adjusted for multiple comparisons, and do not model gate or readout noise. Unit tests use synthetic counts to check the analysis; they are not QPU measurements.

## Optional physical backend path

With a locally installed, supported Qiskit/Qiskit Runtime environment and an authenticated account, the following commands first transpile for an explicitly selected backend; submission is a separate explicit action:

```sh
python3 qpu_transport.py --backend BACKEND
python3 qpu_transport.py --backend BACKEND --submit --shots 8192
python3 qpu_transport.py --retrieve PATH/TO/submission.json
```

The adapter records backend target information, connectivity where exposed, native operation names, shot limits, layout, logical and transpiled metrics, QPY circuits, and calibration properties when available. Retrieval saves raw counts, pointwise 95% Wilson intervals, invalid-state leakage, decoded phase masses without postselection renormalization, and TVD against ideal probabilities. A noisy simulation is explicitly marked as not run.

The local environment used for this implementation has neither `qiskit` nor `qiskit-ibm-runtime`; therefore the adapter has not been SDK-tested, no target-aware compilation was performed, no backend was queried, and no physical job was submitted. The offline five-qubit suite is numerically validated against its independent classical reference. It does not validate collision, full two-phase hydrodynamics, or a physical water/air dam break.
