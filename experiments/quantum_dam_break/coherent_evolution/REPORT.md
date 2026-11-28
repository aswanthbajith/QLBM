# Continuous two-phase quantum LBM

**Research evidence through 28 November 2026.** The complete D3Q19 hydrodynamic and D3Q7 phase populations now pass from one reversible timestep to the next. A 1,280-step dam-break replay reproduced the M38 numerical data byte for byte. On a separate eight-cell lattice a memory-budgeted circuit performed the same number of timesteps, returned every temporary wire to zero and reversed back to its input. A controlled phase-current perturbation also exposed a limitation of the inherited momentum equation.

## What was recovered and changed

The starting point was the 35,175,023-byte M38 project archive, SHA-256 `baaedef44706964d5234473fb31618be6bd17f9a64701afb29899ee98f0dd691`. All 637 manifest entries were checked. The M38 parent is `a2bd1a3e1a3bafc56b712cd5a46dc39b69833c13`. Its one-step coupled update, time composition, inverse, boundary permutation and integrated benchmark existed before this work. We reran the small-grid population checks and compared the original trajectory against the archived M30 and M37 fields. The optional public solver now supports a user-specified register budget, sharing of physical face calculations, reuse of local workspace, and endpoint phase-mass and flux measurements. The recovered protected baseline and published physical coefficients are preserved.

| Algorithm or physical question | Status | Evidence |
|---|---|---|
| Representation of two phases | Verified in simulation | 19 signed hydro words and 7 signed phase words per site. The phase fraction controls fluid properties. Gas and liquid share the lattice. |
| Coupled nonlinear collision and material properties | Verified for the discrete update | Variable MRT shear rate, pressure-based equilibrium, chemical potential, capillary acceleration, gravity, viscosity, phase equilibrium and phase source connect to population wires. |
| Interface gradient, unit normal, sharpening and limiting | Integrated and exercised | Reversible stencil, norm, guarded square root/division, directional source and bounded face correction. Flux tests exercise an active limiter. |
| Bidirectional coupling | Demonstrated for specific interventions | Velocity changes phase evolution, curvature and material contrast change hydro evolution. An independent kinetic phase current is invisible to the current first hydro collision at fixed phase fraction. |
| Quantum streaming, wall reflection and spatial access | Verified for the declared closed rectangular geometry | Both families stream on an explicit permutation. Neighbor values are routed from physical site wires. The prepared hydrostatic background is classical. |
| Continuous multi-step computation | Verified on basis inputs and small coherent tests | Connected gates use the preceding bank as input. The simulator can inspect a copy for validation. Fluid values are never re-prepared between timesteps. |
| Reversible dissipation and memory management | Verified with stated resource bounds | Retain input information, copy the dissipative output, undo local work and recompute checkpoints. The full-grid memory-minimal schedule is a compiled estimate. |
| Conventional quantum simulation | Verified on tractable instances | Independent Aer and Qulacs statevectors, a scalar walk of a serialized Qiskit timestep and sparse multi-branch interference. Full-grid execution uses a bit-packed gate simulator. |
| Integration and provenance | Verified | Public installed module, QCFD component, compiler and orbit-swap reuse, installable wheel, two reference datasets and Git history. Historical original commit IDs and recovered snapshots are distinguished. |
| Physical fidelity and advantage | Open | High-ratio momentum flux, steady Laplace jump, dynamic interfacial stress, quantitative Rayleigh–Taylor growth and dam-break grid convergence. Hardware execution and end-to-end quantum advantage remain open. |

[Gate mathematics, folder map and algorithms](ARCHITECTURE.md) · [Papers, code, assumptions and technology decisions](SOURCE_AUDIT.md)

## The continuous evolution experiment

For one fixed-point timestep \(F\), the clean time oracle computes \((x,0)\mapsto(x,F^{\circ T}(x))\), where \(F^{\circ T}\) means applying the timestep successively \(T\) times. A population word contains k+3 signed bits for k fractional bits. Workspace includes every cell, neighbor, arithmetic carry, retained intermediate and active population bank. The adjoint restores the complete initial state because enough information survives dissipative collision. The same gates define the linear evolution on superpositions of whole fluid configurations.

| Execution | Independent checks and observations |
|---|---|
| 4×4×4, 48 fractional bits | Separate 1, 2, 4, 8, 16, 32 and 64 step circuits. Each endpoint matched all 1,664 integer population words. The reference evaluated 106,496 population-word updates through 64 steps. Largest floating errors in f/h were 9.82×10⁻¹³ / 2.57×10⁻¹³. Phase mass was exact in ticks. All temporary banks cleared and all inverses passed. |
| 2×2×2, 48 fractional bits, 1,280 steps | The 64-bank schedule used 4,993 timestep-oracle applications forward, then 4,993 for the adjoint. Two implementations of the workspace produced the same 10,608-bit endpoint. The independent integer and floating solvers tracked 266,240 population-word updates. The circuit was decoded at the endpoint and reversed completely. Maximum population errors through the trajectory were 9.57e-12 for f and 1.1e-13 for h. |
| 2×2×2, 32 fractional bits, native hierarchy | Independent scalar execution of the serialized Qiskit operands and kernel gates verified 7,280 output bits and restoration of the full input over 32 steps. With workspace recycling, this traversed 31,277,010,264 elementary gate instances including the adjoint. |
| Eight-step interference | Four initial configurations independently varied the hydro and phase fields. A phase mark controlled by a regional volume bit gave the predicted sign on one branch. Undoing the fluid work and unpreparing the population data left four path outcomes with probability ¼ each. The unmarked control returned to the single initial outcome. The two-qubit reference interferometer used Qiskit. |
| Actual arithmetic superposition | A 17-qubit signed multiplication/tie circuit was run through Qiskit Aer and Qulacs on 16 complex components. All 131,072 amplitudes and its inverse were compared. Maximum L² discrepancy was 1.87×10⁻¹⁶. A separate nine-qubit signed-accumulation test exercised both simulators. |
| 32×16×16 benchmark, 48 fractional bits, 1,280 steps | Two full-grid replays used retained history. All nine arrays agreed byte for byte with M38, including both endpoint population banks, 21 field snapshots and the full 1,280-row history. The complete field file SHA-256 is `450657d4c26a298b49c11cc6a56b05bf057dff9511b354e3bab88bac69a3b39a`. Across the trajectory 272,629,760 f/h population entries were compared with a separate floating solver. |

Against the archived M30 classical snapshots, maximum phase RMSE was 4.98e-11, maximum velocity error was 4.26e-10 and maximum pressure error was 6.1e-13. No wet-cell classifications or front, width or height values differed. The front advanced from 11 to 31, wetted width from 8 to 16, and water-column height fell from 10 to 3. Across the new trajectory the liquid-volume drift was zero fixed-point ticks and the phase stayed within bounds. The word-level integer checker evaluates independently programmed arithmetic on the compiled graph. The floating checker has a separately coded population update and pull streaming. The separate recovered M37 comparison is also recorded. These tests establish numerical reproduction of the discrete model. M30 and the new floating reference share that model's physical assumptions.

[Small-grid ladder](results/ladder.json) · [Long, recycled run](results/long_recycled.json) · [Independent native gate walk](results/native_recycled32.json) · [Full-grid comparison](results/recycled_comparison.json) · [Four coherent paths](results/four_branch.json)

## What the resource savings cost

The shared-face circuit generates each oriented pressure contrast and weighted product once for an endpoint pair. A dedicated tie flag preserves the asymmetric round-to-nearest rule under face reversal. A 4,096-case signed multiplication check included 832 halfway cases. The compiler also finds uniquely initialized routed/constant words, undoes them after their final use and rematerializes them on reversal. It mapped 8,586 eligible bit planes onto 2,034 simultaneous slots and released 232 loads early.

| Per production timestep | M38 | Shared faces | Shared faces and recycled workspace |
|---|---:|---:|---:|
| Temporary logical qubits | 347,766,784 | 347,766,784 | 294,092,800 |
| One population bank | 10,862,592 | 10,862,592 | 10,862,592 |
| X + CNOT + Toffoli | 189,185,683,584 | 161,074,914,432 | 161,207,732,352 |
| Toffoli | 73,991,749,632 | 62,153,244,672 | 62,153,244,672 |
| Logical depth upper bound | 14,626,584 | 12,460,458 | 12,462,838 |

At 1,280 steps the 13-bank schedule needs 26,741 applications versus 72,171 for the inherited midpoint split at the same bank count. The new scheduler uses a destination temporarily as workspace. It matched exact shortest schedules in 30 tractable bank/horizon cases. Its large-case global optimality is unknown.

| Optimized production schedule | Banks | Logical qubits | Step applications | Status |
|---|---:|---:|---:|---|
| Retain population history | 1,281 | 14,209,073,152 | 1,280 | Executed on full grid in basis simulation |
| Budgeted population history | 64 | 989,298,688 | 4,993 | Full-grid cost projection. Actual 64-bank execution on eight cells. |
| Budgeted population history | 13 | 435,306,496 | 26,741 | Full-grid cost projection |
| Clean downstream half-tank volume | 13 | 435,306,568 | 53,482 | Includes adjoint evolution and a 61-bit output. Tested end to end on eight cells. |

The 13-bank production circuit has 1,917,862,808,576 X, 2,646,898,192,242,304 CNOT and 1,662,039,915,773,952 Toffoli. A standard exact CCX decomposition uses seven T/T† gates, giving 11,634,279,410,417,664 T/T† before fault tolerance. Preparing this known initial fluid costs 3,569,418 X gates. Full population readout takes 10,862,592 bits. Regional phase volume uses 28,672 signed additions, 72 additional wires and 61 result bits, and requires reversing the time circuit to erase the final populations. On basis inputs the outputs are deterministic. General superposition preparation, shot requirements, physical routing, fault-tolerance costs and wall-clock advantage require separate assumptions and measurements.

[Stage-by-stage costs, space/precision scaling and full I/O](results/resources_recycled.json) · [Recycling equivalence](results/recycling.json) · [Signed rounding and schedule checks](results/structure.json)

## The mass–momentum coupling limitation

The gate interventions produced velocity → phase response 0.00424977, curvature → hydro response 1.86895×10⁻⁶, and material → hydro response 4.81520×10⁻⁴. Zero surface tension and equal-material controls removed their respective signals. The largest gate/reference difference on these response fields was 1.28×10⁻¹³.

A stronger test started with identical f and local phase fraction, then moved ±1/256 of a phase population between rest and +z at one interior cell. The next f populations were exactly identical, but the two runs transported different phase masses into two cells. At density ratio 831.67 under shear, the difference in total streamwise density-weighted momentum was −7.39875×10⁻⁶ in lattice units. An independent classical calculation reproduced the response. The raw momentum difference vanished at equal density or uniform velocity. The test isolates sensitivity to independent kinetic phase flux. Translating this into a continuum conservation claim also requires accounting for wall forces and the derivation of the momentum equation.

To measure the missing quantity directly, a new signed endpoint observable accumulates the two incoming phase directions across each internal cut. All 180 plane transfers on a 4³ grid matched the independently evolved change in regional phase mass exactly, including forward and backward transfer and two limiter-active steps. Three sections of the full dam-break grid passed at the first step. On the x=11 cut it measured 226,626,755,013,362 ticks. Measuring that 256-face section costs 512 signed additions/subtractions and 60 result bits. The present production dynamics now expose the actual limited flux. A momentum correction has yet to be derived and benchmarked.

[Controlled perturbation](results/momentum.json) · [Directional coupling](results/coupling.json) · [Exact phase transport and readout](results/flux_balance.json)

## Alternatives, physical validation and failures

- The tested quadratic Carleman reductions retained f⊗f, f⊗h and h⊗h features and were fitted to this same three-dimensional step. Qiskit/OpenQASM and Qulacs verified the dilation and joint flag probabilities on tractable states. A curved test had maximum h error 0.0361 after one step with one mode per family. Adding two or three spatial modes per family gave 0.02149 and 0.02075 on the first held-out state. All exceeded the 10⁻⁸ criterion. A flat state near the interface threshold also produced a finite sharpening response (0.01293 at perturbation 10⁻⁸). These reductions were rejected for the production solver. Other closures remain open.
- Fakhari et al.'s pinned 2D Fortran source was independently compiled and executed. Seven shared operators were checked at 3,528 samples from two snapshots. The maximum chemical-potential and capillary-acceleration discrepancies were 2.33×10⁻¹⁵ and 3.57×10⁻¹⁵. The maximum unfiltered normal discrepancy was 0.99994 in the bulk, owing to a different gradient cutoff. The resolved-normal comparison covered 422 samples. A complete independent external 3D validation remains open.
- A hydrostatic control stayed below 5.70×10⁻¹⁴ speed over 16 steps. A shifted interface moved in the prescribed direction, and the nominally stationary diffuse profile changed locally by 0.01030 at 32 steps. Manufactured smooth-layer viscous errors fell from 27.37% to 8.26% to 2.16% under refinement. This measures spatial force consistency. Sharp evolving layer traction and dam-break grid convergence remain open. The preserved M37 grid study reports a common physical time of 0.205926 s across its usable trajectories and records its convergence criterion as failed. The current full-grid replay reproduces the chosen baseline resolution. It does not supply a new dam-break convergence order.
- A sphere initialized without an imposed pressure jump reached 2.473 and 2.693 times the Laplace target at matched early acoustic times on 16³ and 32³. Equilibrium accuracy is unresolved. The high-density-ratio heavy-over-light signed mode went from +0.400 to −2.703 by step 256 with planar initial pressure and to −2.122 with column pressure. Reversing the layer order gave +0.226 and zero gravity gave +0.369. At density ratio 3 the unstable case gave +0.451. The high-ratio gate case tracked the independent equations to 8.05×10⁻⁹ in f. Quantitative Rayleigh–Taylor growth has not been accepted.
- The strict validator now checks the material laws against the actual archive before accepting comparison, rejects incompatible checkpoint configurations and preserves the last committed progress on a failed retry. A stopped simulation was resumed using stored simulator bits. Those disk files are a host recovery mechanism. Quantum checkpointing is the distinct, measurement-free gate recomputation schedule.
- The release regression comprised 36 connected/M38 tests, 594 upstream unit tests and 439 earlier dam-break tests. Two historical optional M2 native tests were deselected. One requires a D2Q9 native constructor unsupported by the installed upstream version, and the other previously ended with process exit 137 during dense density-matrix evolution, before its assertion. The original unsupported paths remain outside this acceptance. The isolated wheel was installed and verified outside the checkout on a nonuniform field, including exact full populations and signed flux readout.

[Reduced-circuit study](results/reduced.json) · [Enriched-mode held-out cases](results/modal.json) · [Physical benchmarks](results/physics.json) · [Interfacial stress refinement](results/force_refinement.json) · [Density sensitivity](results/stratification.json) · [External source comparison](results/author_fortran.json)

**Next scientific objective.** Derive a discrete hydrodynamic momentum flux consistent with the actual limited phase transport, including wall impulse and the pressure-based MRT source. Check the same perturbation at unit and high density ratio and on multiple grids before changing the preserved production branch. A matched external 3D implementation is needed to evaluate steady Laplace pressure, evolving interfacial shear and Rayleigh–Taylor growth. A smaller quantum representation must reproduce these same tests and include input, success probability and readout costs.
