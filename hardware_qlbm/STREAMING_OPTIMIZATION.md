# Streaming optimization — 1 December 2026

## Result

The legacy full-link D2Q9 bounce-back circuit enumerated address transpositions. The factored circuit in `walls_increment.py` implements the same permutation by computing the invalid-direction and wall-hit predicates, conditionally applying the existing reversible coordinate shifts, and swapping both velocity bits on a wall hit. Four clean work qubits are uncomputed at the end.

| Logical circuit | Gates | ASAP depth | Max controls | Work qubits |
|---|---:|---:|---:|---:|
| D1Q3 periodic shift | 4 | 4 | 2 | 0 |
| D2Q9 specular axis shifts | 18 | 9 | 3 | 0 |
| D2Q9 full-link legacy transpositions | 378 | 378 | 7 | 0 |
| D2Q9 full-link factored circuit | 42 | 36 | 5 | 4 |

The factored full-link circuit reduces the recovered logical gate count by 88.9% and the measured logical depth by 90.5%. The depth is an ASAP schedule over the ordered gate list; disjoint supports can share a layer. Multi-controlled X operations count as one logical gate here, so these numbers are not native hardware costs.

## Exactness checks

The factored circuit matches the index-based full-link reference for all 512 system basis states, including identity on every invalid velocity code. A normalized complex superposition over all system states is mapped with maximum amplitude error `0.0`, and all four work qubits return to zero. A combined collision-plus-streaming statevector run agrees with the independent streaming reference within `4.5e-16` maximum population error.

The 12-step closed-wall proxy produces 13 snapshots. Its maximum population difference from the index-based transport reference is `7.8e-16`; the maximum phase-mass error is `7.1e-15`; and the maximum momentum-budget residual, including body force and discrete wall impulse, is `2.7e-15`. The new outputs are in `increment_results/stream_optimized/`. Older recovered results remain in their original paths.

## Whole-step resources and limits

For the first 4×4 step, the logical circuit uses 233 state-preparation gates (up to 8 controls), 88 collision-dilation gates (up to 12 controls), and 42 streaming gates (up to 5 controls). It has 9 population qubits, 4 collision-environment qubits, and 4 streaming work qubits: 17 qubits total. Reading all registers would measure 17 qubits; the 9 population bits carry the decoded populations, while collision environment bits are marginalized and the streaming work bits should read zero.

The collision target and state-preparation angles are computed classically, and physical populations are decoded using known phase-mass scales. This remains a hybrid simulator model. The pressure, forcing, and recoloring closure is the recovered low-density-contrast proxy, not a validated water-air model.

Qiskit and `qiskit-ibm-runtime` are unavailable in the local environment. Native two-qubit counts, transpiled depth, layout, routing SWAPs, calibration, and backend results are therefore unavailable. No QPU job was submitted. The logical circuit is locally verified; native synthesis and physical execution remain blocked by the missing local SDK/backend path.

## Reproduction

From `hardware_qlbm/`:

```sh
python3 streaming_optimization.py
python3 dam_increment.py
python3 export_increment.py \
  --input increment_results/stream_optimized/dam_bounceback_fields.npz \
  --output increment_results/stream_optimized/visualization
```

These commands use only the local NumPy gate simulator and write new optimization outputs under `increment_results/stream_optimized/`.
