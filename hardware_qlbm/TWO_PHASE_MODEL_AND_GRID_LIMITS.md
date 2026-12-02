# Two-phase D2Q9 candidate and validation gates

## Explicit candidate model

For phase `p ∈ {l,g}` and D2Q9 direction `i`, the state is a nonnegative population `f_i^p(x,t)`. With lattice velocities `c_i`, weights `w_i`, and `c_s²=1/3`, define

`rho_p = Σ_i f_i^p`, `j_p = Σ_i c_i f_i^p`, and `u_p=j_p/rho_p` for nonzero phase density.

Reference densities `rho0_l` and `rho0_g` distinguish physical mass from occupied volume. The liquid mass fraction and volume fraction are

`Y_l = rho_l/(rho_l+rho_g)`,

`alpha_l = (rho_l/rho0_l) / (rho_l/rho0_l + rho_g/rho0_g)`.

The implementation provides both quantities and accepts `(1000, 1.2)` as one water/air-like reference-density pair. That pair is illustrative; it is not a calibrated lattice-unit parameter set. Phase-specific BGK relaxation uses

`nu_p = c_s²(1/omega_p - 1/2)`

for `dt=dx=1` and the deliberately restricted positivity-compatible test domain `0 < omega_p <= 1`.

The local candidate collision first applies a conservative interphase drag impulse

`J_l = beta * (rho_l rho_g/(rho_l+rho_g)) * (u_g-u_l)`, `J_g=-J_l`, `0 <= beta <= 1`,

through `delta f_i^p = w_i (c_i·J_p)/c_s²`, and then performs phase-specific BGK relaxation toward the second-order D2Q9 equilibrium. The correction sums to zero mass and to momentum `J_p`; therefore the drag exchanges phase momentum while preserving mixture momentum. Before BGK, it contracts relative velocity by `1-beta` and reduces relative kinetic energy by `0.5*reduced_mass*beta*(2-beta)*|u_l-u_g|²`. Convex BGK relaxation also preserves the phase moments. This algebra is local and is not an interface force. Inputs that leave the supported nonnegative population domain are rejected rather than clipped.

The ideal-mixture baseline is `p=c_s²(rho_l+rho_g)`. It is barotropic and miscible; it has no surface tension. A separate free-energy primitive is implemented for a volume-fraction field:

`F[alpha] = ∫ [A/4 alpha²(1-alpha)² + kappa/2 |grad alpha|²] dx`,

`mu = A/2 alpha(1-alpha)(1-2alpha) - kappa laplacian(alpha)`,

with a candidate Korteweg pressure tensor built from `alpha`, `mu`, the bulk free energy, and `grad(alpha)`. Its current validation is only a uniform-field smoke check. No parameter calibration, stable lattice forcing, wetting boundary, or dynamic capillary validation exists.

The intended continuum phase transport is

`∂t alpha + ∇·(alpha u) = ∇·(M ∇mu)`.

At the time this local-component model was added, this advection/diffusion equation, its coupling to discrete phase populations, and capillary forcing were not implemented. A separate periodic continuum NSCH timestep has since been added in [`two_phase_solver.py`](two_phase_solver.py), with its own small-grid direct-DFT reference in [`two_phase_reference.py`](two_phase_reference.py). That backend does not complete this candidate's two-population D2Q9 collision model or make it a quantum solver; see [`TWO_PHASE_SOLVER_SPEC.md`](TWO_PHASE_SOLVER_SPEC.md).

## Quantum probability and physical mass

For known phase masses `M_p`, global normalization encodes `P(x,i,p)=f_i^p/(M_l+M_g)` and decodes each phase with the common factor `M_l+M_g`. The global gas probability is `1/(r+1)` for phase mass ratio `r=M_l/M_g`.

Phase-balanced normalization encodes `P(x,i,p)=f_i^p/(2M_p)` and decodes phase `p` with `2M_p`. Each phase receives half the ideal samples, regardless of its physical mass. This reduces rare-gas sampling error only when the phase masses are known externally; it does not estimate an unknown gas mass. Quantum-state normalization is not physical mass conservation. Raw counts and phase-specific decode factors must be reported separately.

The audited ideal multinomial study uses 8,192 shots, 512 deterministic replicates, and ratios 1:1, 10:1, 100:1, and 833.33:1. At 1:1 both encodings allocate an expected 4,096 gas shots. At 10:1 global normalization allocates 744.7 expected gas shots versus 4,096 balanced; mean absolute relative gas-mass error is 2.81% versus 0.919%. At 100:1 it allocates 81.1 versus 4,096 shots and error is 8.61% versus 0.893%. At 833.33:1 it allocates 9.82 versus 4,096 shots and error is 26.36% versus 0.872%; the global 95th-percentile absolute mass error is 62.96% versus 2.05%, and mean conditional gas-shape TVD is 42.11% versus 1.97%. Wilson intervals use the observed gas counts pooled across the independent replicate circuits. These are ideal multinomial results on prescribed static profiles; they exclude device noise, drift, unknown-mass estimation, and all fluid evolution. Full replicate data and statistics are in `increment_results/phase_balance/phase-balance-20261201-audited/`. The earlier `phase-balance-20261201-final/` raw artifact is preserved and marked superseded because its Wilson interval used theoretical expected counts.

## Validation completed and not completed

The local collision/drag component sweep has 288 seeded cases: four liquid-to-gas population-density ratios (1, 10, 100, 833.33), three relaxation pairs, three drag strengths, and eight reproducible seeds on a 4×4 field. A separately implemented scalar-loop reference agrees with the vectorized target to maximum absolute error `1.71e-13`. Maximum phase-mass error is `4.55e-13`, mixture-momentum error `4.98e-14`, analytic drag-impulse error `4.91e-14`, and the smallest output population is positive (`0.01626`). The recorded checks cover local conservation and positivity only. Uniform closure checks do not validate nonuniform interface behavior.

The new NSCH backend supplies a spatial timestep and an independent 4×4 implementation oracle, but no resolved interface motion, capillary-equilibrium check, Laplace-pressure check, positivity-preserving phase diffusion, or physical dam-break reference has been validated. The D1Q3 hybrid transport/collision work remains a separate reduced model. The recovered parent QLBM two-phase proxy also remains untouched; neither model is claimed to implement the other's closure.

## 4×4 dam-break decision

The recovered 4×4 proxy starts with liquid in a 3×2 block and gas in the remaining ten sites. It has only four lattice nodes along either axis; there is one gas row below the liquid block and two gas columns beside it. The interface thickness in lattice nodes is uncalibrated. A diffuse interface, near-interface gradients, phase bulk, and wall effects cannot be separated or checked under grid refinement on this domain. The existing proxy also uses a low density contrast, simplified recoloring and forcing, and no calibrated capillary stress. Calling its motion a resolved water/air dam break would overstate what it computes.

Do not increase the grid and label the result a dam-break validation yet. First require these gates in a separately implemented classical reference:

1. A stationary planar interface with conserved phase masses, nonnegative populations, and negligible spurious velocity.
2. Static curved drops whose pressure jump converges to `Δp=σ/R` under spatial refinement for a declared surface tension `σ`.
3. Measured interface width and bulk regions that remain distinct as resolution increases, plus stable phase transport and wall-wetting/contact-angle checks.
4. An independent classical dam-break comparison with declared initial/boundary conditions and convergence of mass, front position, and height-time observables.

Only after these tests pass should grid size and quantum/hybrid resource estimates be selected. The present code has not passed these gates and produces no validated dam-break output.

## Execution boundary

An actual hybrid time step would require classical reconstruction of phase moments, calculation of drag/capillary/phase-field targets, construction or selection of local collision operations, streaming, and readout. Unless the target and required feedback are encoded as a coherent quantum algorithm, the next state is classically calculated and re-prepared between circuit calls. No continuous full-state quantum evolution, QPU run, or quantum advantage is claimed here.
