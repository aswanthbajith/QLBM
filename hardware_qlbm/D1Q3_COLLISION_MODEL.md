# D1Q3 two-phase collision: mathematical model and quantum interpretation

## Population model

At a lattice cell, let `f[v,p] >= 0` be the population for velocity `c_v` and phase `p`, with

`c = (0, -1, +1)`, `p in {liquid, gas}`, and `w = (2/3, 1/6, 1/6)`.

The phase density and momentum are

`rho[p] = sum_v f[v,p]`,

`j[p] = sum_v c_v f[v,p]`.

The current implementation uses the second-order D1Q3 equilibrium

`f_eq[0,p] = rho[p] * (2/3 - u[p]^2)`,

`f_eq[-1,p] = rho[p] * (1 - 3*u[p] + 3*u[p]^2) / 6`,

`f_eq[+1,p] = rho[p] * (1 + 3*u[p] + 3*u[p]^2) / 6`.

These weights satisfy `sum_v f_eq[v,p] = rho[p]` and `sum_v c_v f_eq[v,p] = rho[p]*u[p]`. The BGK target is

`f_star[v,p] = (1 - omega[p])*f[v,p] + omega[p]*f_eq[v,p]`,

with `0 < omega[p] <= 1`.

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

The equilibrium is positive when the rest population is nonnegative, requiring `|u| <= sqrt(2/3)`; the two moving equilibrium polynomials are positive for real `u`. The implementation also checks the relaxed target and rejects values below its numerical tolerance. The validation suite uses nonnegative populations and relaxation rates in `(0,1]`; it does not validate arbitrary high-Mach or strongly forced states.

## What the quantum circuit implements

`collision_increment.bgk1` computes the nonlinear, population-dependent target classically. `collision_increment.transition` then builds a nonnegative column-stochastic direction redistribution matrix `T` for each fixed position and phase, with `T @ source = target`. A reversible gate dilation records direction changes in two environment qubits and applies the corresponding direction XOR. Marginalizing the environment yields the intended stochastic redistribution of computational-basis probabilities.

This is a quantum channel implementation of a classically selected stochastic map. The complete adaptive collision is hybrid: the target and rotation angles depend on classically reconstructed populations. It is not one fixed linear quantum unitary that computes the nonlinear BGK rule from an arbitrary unknown state. The local gate-statevector tests compare output probabilities with an independent scalar BGK expression; they do not demonstrate a physical QPU collision.

The balanced state encoding assigns probability `1/2` to each nonempty phase and encodes a physical population as `P[v,p] = f[v,p]/(2*M[p])`, using known physical phase mass `M[p]`. Therefore quantum-probability normalization is distinct from physical mass conservation. Measurement-based feedback may additionally impose a known phase mass by classical rescaling; any such correction must be reported with the raw counts and factors.

## Validation and limits

`collision_increment.py` checks coupled and uncoupled maps against the expanded scalar formula over 128 reproducible cases, four phase-mass ratios, and multiple nonequilibrium inputs. It separately checks phase mass, the relevant momentum invariant, and positivity. The saved results are under `increment_results/collision_verified/validation.json`; execution is an exact local NumPy gate-statevector calculation with environment marginalization.

The separate 4x4 D2Q9 proxy computes a classical BGK/recoloring target with a body-force shift, dilates its local redistribution into a gate channel, then performs exact classical reconstruction and re-preparation between time steps. Its reference uses the same simplified collision target with an independent index-based streaming permutation. It has no calibrated surface-tension stress, validated equation of state or hydrostatic dam-break initialization, or independent water/air benchmark. This is not a derived D2Q9 two-phase collision operator or a validated dam-break closure. Those equations and validation are prerequisites before that proxy can be presented as physical hydrodynamics.
