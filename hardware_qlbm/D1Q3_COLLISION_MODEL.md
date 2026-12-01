# D1Q3 two-phase collision: mathematical model and quantum interpretation

## Population model

At a lattice cell, let `f[v,p] >= 0` be the population for velocity `c_v` and phase `p`, with

`c = (0, -1, +1)`, `p in {liquid, gas}`, and `w = (2/3, 1/6, 1/6)`.

The phase density and momentum are

`rho[p] = sum_v f[v,p]`,

`j[p] = sum_v c_v f[v,p]`.

The current implementation uses the second-order D1Q3 equilibrium

`f_eq[0,p] = rho[p] * (2/3 - u[p]^2)`,

`f_eq[-1,p] = rho[p] * (1/6 - u[p]/2 + u[p]^2/2)`,

`f_eq[+1,p] = rho[p] * (1/6 + u[p]/2 + u[p]^2/2)`.

For an uncoupled phase, `u[p] = j[p]/rho[p]` when `rho[p] > 0`; vacuum uses zero velocity. A single fluid follows the same equations with the phase index omitted. The BGK update is

`f_star[v,p] = (1 - omega[p])*f[v,p] + omega[p]*f_eq[v,p]`,

with `0 < omega[p] <= 1`.

## Mass, momentum, and positivity

The equilibrium mass is

`sum_v f_eq[v,p] = rho[p] * ((2/3-u^2) + (1/6-u/2+u^2/2) + (1/6+u/2+u^2/2)) = rho[p]`.

Its momentum is

`sum_v c_v f_eq[v,p] = f_eq[+1,p] - f_eq[-1,p] = rho[p]*u[p]`.

Since `j[p] = rho[p]*u[p]`, the BGK update preserves both moments:

`rho_star[p] = (1-omega[p])*rho[p] + omega[p]*rho[p] = rho[p]`,

`j_star[p] = (1-omega[p])*j[p] + omega[p]*rho[p]*u[p] = j[p]`.

For `rho > 0` and nonnegative populations, `|j| <= rho`, so `|u| <= 1`. The moving equilibrium populations are positive for every real `u`: the quadratics `1/6 ± u/2 + u^2/2` have negative discriminant. The rest equilibrium is nonnegative only when `|u| <= sqrt(2/3)`. Thus nonnegative input alone does not guarantee a nonnegative target at high velocity. For `0 < omega <= 1`, the update is a convex combination of input and equilibrium; it preserves positivity only when both are nonnegative. The implementation rejects targets outside this supported region rather than clipping a materially negative population.

## Coupled and uncoupled momentum rules

For uncoupled phases, the code sets `u[p] = j[p]/rho[p]` when `rho[p] > 0`, and zero otherwise. Then

`sum_v c_v f_star[v,p] = (1-omega[p])*j[p] + omega[p]*rho[p]*u[p] = j[p]`.

Each phase momentum and phase mass are conserved locally by collision.

For coupled phases, both phases use the relaxation-weighted common velocity

`u = (sum_p omega[p]*j[p]) / (sum_p omega[p]*rho[p])`,

or zero when the denominator is zero. Each phase still conserves its local mass. The mixture momentum after collision is

`sum_p sum_v c_v f_star[v,p]`

`= sum_p j[p] + u*sum_p omega[p]*rho[p] - sum_p omega[p]*j[p]`

`= sum_p j[p]`.

The phase momentum changes can be nonzero and exchange oppositely; the tested invariant is their mixture sum. This is a reduced BGK coupling rule, not a calibrated interfacial force or a complete immiscible-fluid closure.

The local equilibrium is an isothermal, second-order low-Mach closure. It has no body force, pressure correction, capillary stress, interface force, viscosity calibration, or boundary treatment. The validation suite does not establish accuracy for arbitrary high-Mach or strongly forced flows.

## What each implementation component does

| Component | Classification | What it establishes |
|---|---|---|
| `bgk1` | Classical nonlinear operator | Computes the phase densities, momenta, selected velocity rule, equilibrium, and relaxed target from known populations. |
| `bgk1_reference` and `collision_validation.scalar_reference` | Scalar classical references | Evaluate the expanded equilibrium polynomials in explicit cell/phase/direction loops. The validation script's reference is separately implemented and does not call `bgk1`; neither reference is a quantum circuit. |
| `transition` | Classically computed stochastic matrix | Builds a nonnegative column-stochastic map `T` for one known source/target pair. Its columns sum to one and `T @ source = target`. |
| `dilation` | Reversible logical gate construction for one fixed `T` | Uses two environment qubits to encode the direction-change outcome and controlled rotations/X gates. |
| `simulate` | Custom NumPy statevector simulation | Applies preparation and logical gates, sums over the environment, and decodes with externally supplied phase-mass scales. It is not Qiskit execution or a QPU measurement. |
| `qpu.py` | Optional Qiskit circuit adapter | Converts the logical gate list to Qiskit operations. A circuit build or generic transpilation alone is not physical hardware validation. |

For one fixed, classically selected `T`, the system-plus-environment unitary is a Stinespring dilation; tracing out or measuring and ignoring the two environment qubits gives a completely positive, trace-preserving channel on the system. The unitary dilation is reversible only while the environment is retained. The reduced system channel is generally dissipative and loses direction information to the environment. No postselection is required by the local probability simulation.

## Fixed-channel obstruction and the chosen pure-amplitude encoding

The `+/- 1/2` equilibrium midpoint example is an obstruction to one fixed stochastic matrix acting linearly on classical population vectors: BGK fixes both positive equilibria but moves their positive midpoint. That convex-mixture argument alone is not enough to rule out every quantum channel on the implementation's pure-amplitude encoding, because the encoded midpoint is not the same density matrix as an equal mixture of two encoded pure states.

A separate witness addresses the actual balanced pure-amplitude encoding. Set both physical phase masses to one and put all populations in one cell. Let the liquid populations be `f_liquid=(0,t,1-t)` in rest/left/right order, and let the gas be `f_gas=(1,0,0)`. With coupled `omega=(1,1)`, the common velocity is `u=(1-2*t)/2`; the inputs and targets stay nonnegative for every `t in [0,1]`. The balanced input state is

`|psi(t)> = sqrt(t/2)|liquid,left> + sqrt((1-t)/2)|liquid,right> + sqrt(1/2)|gas,rest>`

on the liquid-left, liquid-right, and gas-rest basis states. The target probability of liquid-rest is

`P_liquid,rest(t) = f'_liquid,rest/2 = 5/24 + t/2 - t^2/2`.

For any one fixed deterministic CPTP channel followed by this population measurement, the outcome probability is an expectation of a fixed POVM effect in `|psi(t)>`. Its most general form on these three amplitudes is

`a*t + b*(1-t) + c + d*sqrt(t*(1-t)) + e*sqrt(t) + g*sqrt(1-t)`.

The square-root functions and affine terms cannot produce the target's nonzero quadratic `t^2` term over the full interval. Thus a single fixed CPTP channel without postselection cannot implement this BGK map on this balanced pure-amplitude family. The independently calculated coefficients and sample values are saved in `collision_validation.py`'s validation report.

This obstruction is scoped to a deterministic fixed channel on the specified encoding and readout. It does not rule out postselection, arithmetic/block-encoding constructions with extra registers, classically selected channel families, or hybrid updates; postselection would require reporting success probability and shot overhead. Here, `bgk1` computes a target from known classical populations, `transition` builds the stochastic map for that source/target pair, and `dilation` realizes that map with environment ancillas. The overall adaptive procedure is hybrid, not a nonlinear operation applied to an unknown quantum state.

The balanced state encoding assigns probability `1/2` to each nonempty phase and encodes a physical population as `P[x,v,p] = f[x,v,p]/(2*M[p])`, using known physical phase mass `M[p]`. Quantum probability always sums to one; that identity is not physical mass conservation. A measured valid probability is decoded with the external factor `2*M[p]`. Finite-shot feedback may additionally rescale reconstructed populations to a known phase mass; any such correction must retain and report raw counts and correction factors.

## Validation and limits

`collision_validation.py` expands the reproducible parameter sweep across 416 equilibrium and nonequilibrium inputs, four relaxation pairs, density ratios 1, 10, 100, and 833.33, coupled and uncoupled modes, and fixed seeds. It checks every vectorized target against a separately written scalar reference, then checks 64 selected cases through the exact local statevector channel simulator. The saved output is in `increment_results/collision_validation/collision-validation-20261201-final/`. Maximum target/reference error is `2.28e-13`, local phase-mass error `2.28e-13`, required phase or mixture momentum residual `2.28e-13`, decoded channel/target error `3.41e-13`, and probability normalization error `4.45e-16`. The output records phase masses, momentum invariants, positivity, and total quantum-probability normalization separately. It includes both the classical stochastic-map midpoint test and the balanced pure-amplitude fixed-CPTP obstruction. A positive input with `u=0.9` is rejected because the rest equilibrium population is negative. This establishes the limited discrete D1Q3 map and its local channel dilation, not physical two-phase hydrodynamics or physical hardware execution.

The separate 4x4 D2Q9 proxy computes a classical BGK/recoloring target with a body-force shift, dilates its local redistribution into a gate channel, then performs exact classical reconstruction and re-preparation between time steps. Its reference uses the same simplified collision target with an independent index-based streaming permutation. It has no calibrated surface-tension stress, validated equation of state or hydrostatic dam-break initialization, or independent water/air benchmark. This is not a derived D2Q9 two-phase collision operator or a validated dam-break closure. Those equations and validation are prerequisites before that proxy can be presented as physical hydrodynamics.

The saved 416-case report was also audited by `collision_report_audit.py`, which loads the raw saved cases and independently recomputes all 416 vector targets, mass/momentum residuals, and the balanced pure-amplitude witness without importing the production collision module. It reproduced the reported maximum target/reference error `2.2737e-13`, phase-mass residual `2.2737e-13`, required momentum residual `2.2760e-13`, decoded target residual `3.4106e-13`, and probability normalization residual `4.4409e-16`. The exact scalar audit and artifact test are included in the continuation's test suite. This audit confirms the saved reduced D1Q3 data; it does not upgrade the model's physical scope or hardware status.
