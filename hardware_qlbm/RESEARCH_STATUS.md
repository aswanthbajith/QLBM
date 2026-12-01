# Hardware-oriented QLBM status — 1 December 2026

## Provenance

This work continues from recovery commit `134b401` on `research/hardware-efficient-qlbm-recovery`, whose parent is `0cfa336` (`v0.9.2-research`). It is a committed ZIP snapshot plus new local work. It does not recover the reported `research/hardware-efficient-qlbm` branch or commit `5142faa`.

## Status by research area

| Area | Status | Evidence and limits |
|---|---|---|
| D1Q3 phase-balanced encoding and state-conditioned collision | **Numerically validated** | 128 cases across density ratios 1, 10, 100, and 833.33; coupled and uncoupled relaxation; compared against an independent scalar BGK expression. Maximum population difference `5.7e-13`, local phase-mass difference `6.9e-13`, and required momentum residual `2.2e-13`. This validates the declared reduced BGK map only. |
| D1Q3 collision derivation and channel accounting | **Locally verified** | [`D1Q3_COLLISION_MODEL.md`](D1Q3_COLLISION_MODEL.md) derives the coupled/uncoupled BGK invariants and distinguishes physical phase mass from normalized quantum probability. The dilation realizes a classically computed stochastic map; it is not a fixed nonlinear quantum operation or a validated immiscible-fluid closure. |
| D1Q3 periodic streaming | **Locally verified** | All 32 system basis states; 4 logical gates, 4 ASAP layers, no work ancillas. |
| Five-qubit D1Q3 transport preparation suite | **Numerically validated** | Twelve independently prepared circuits cover three mixed phase-mass profiles and zero through three periodic-streaming steps. All 32 basis states, 24 valid states, eight invalid direction states, inverse streaming, four-step periodic return, and four valid complex-superposition lengths pass against an independent coordinate-index reference. Maximum probability error is `4.2e-17`; high-contrast balanced-encoding and Wilson shot requirements are recorded in `increment_results/qpu_transport/`. This is transport only; there is no collision or adaptive feedback in this suite. |
| Compact register and whole-step accounting | **Locally verified** | `RESOURCE_ACCOUNTING.md` fixes the requested 48-bit reference as two bits per D1Q3 population, tabulates compact widths through 32-cell/32×32 theoretical rows, and separately accounts for preparation, collision dilation, streaming/boundaries, ancillas, and readout for implemented examples. The bit-width comparison is not equivalent precision; large-grid circuit costs are not implemented. |
| D2Q9 specular streaming | **Locally verified** | All 512 system basis states; 18 logical gates and 9 ASAP layers. This is the recovered specular boundary rule. |
| D2Q9 full-link bounce-back circuit | **Numerically validated** | All 512 basis states, invalid-code identity, an arbitrary complex superposition, and clean work qubits. The factored circuit uses 42 logical gates, 36 ASAP layers, maximum 5 controls, and 4 work qubits; the recovered transposition circuit uses 378 gates, 378 layers, maximum 7 controls, and no work qubits. |
| 12-step closed-wall binary-mixture proxy | **Numerically validated** | Thirteen saved snapshots; maximum population difference `7.8e-16`, phase-mass difference `7.1e-15`, and momentum-budget residual `2.7e-15` against the discrete reference. Both paths use the same simplified collision target. This is not physical validation. |
| D1Q3 finite-shot feedback | **Locally verified** | Existing 2,048- and 8,192-shot results use ideal multinomial sampling from exact NumPy statevector probabilities. They include no gate noise, readout noise, calibration, or QPU measurements. Phase-constrained mass is imposed by classical rescaling. |
| Five-qubit raw-count analysis | **Locally verified** | Synthetic-count tests cover raw-shot retention, invalid-state leakage, TVD, squared Bhattacharyya fidelity, phase-mass errors and Wilson intervals, and phase/mixture momentum errors with pointwise approximate intervals. This validates the analysis code only; no physical counts exist. |
| Native Qiskit synthesis and routing | **Blocked by an identified technical limitation** | Qiskit and `qiskit-ibm-runtime` are not installed. Native two-qubit counts, routed depth, and SWAP overhead are unavailable. A local account configuration is present but was not opened; backend availability was not queried. |
| Five-qubit transport physical-backend adapter | **Blocked by an identified technical limitation** | Logical circuits, references, and raw-count analysis are prepared. A local IBM account configuration file is present but was not opened; authorization is unverified. Target-aware compilation and the optional IBM Runtime path are not SDK-tested because Qiskit and Runtime are not installed. No backend was queried and no job was submitted. |
| Noisy-device simulation | **Not implemented** | No backend noise model or calibrated noisy simulator is available locally. |
| Physical QPU execution | **Blocked by an identified technical limitation** | No job was submitted. The local SDK path is missing; the account configuration was left untouched. |
| Validated water-air/free-surface closure | **Not implemented** | The 4×4 proxy retains 1.1:1 density, isothermal pressure, simplified forcing/recoloring, and no calibrated surface tension or hydrostatic benchmark. It is not a validated water-air dam break. |

## Probability and physical-mass accounting

The quantum register is normalized. For the balanced phase encoding, a measured probability is decoded with the known phase mass scale `2*M[p]`; normalization of the quantum state does not establish physical mass conservation. Collision checks separately compare phase masses and mixture momentum. In the coupled D1Q3 rule, individual phase momenta may exchange while total mixture momentum is conserved. The phase-conditioned targets are computed classically, so the complete adaptive collision remains hybrid.

## Resource boundary

The first full-link D2Q9 step uses 9 population qubits, 4 collision-environment qubits, and 4 streaming work qubits (17 total). The measured system marginal contains 9 bits; the environment is marginalized and work bits should be zero. Current preparation, collision, and streaming costs are logical gate counts. No native hardware cost or quantum advantage is claimed.
