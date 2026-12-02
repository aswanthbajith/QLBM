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

The new NSCH backend supplies a spatial timestep, an independent 4×4 implementation oracle, and a static continuum interface check: a planar slab remains stationary, and a radius-12 drop's pressure agrees with an independent diffuse-stress integral under dx=1, 0.5, and 0.25 refinement. Evidence is in `increment_results/two_phase_interface/two-phase-interface-20261202T023421Z/`. The separate phase-field population LBM keeps a 64×64 planar slab and a pressure-balanced radius-12 drop bounded for 200 steps; the drop's pressure is within 2.81% of the discrete `sigma/R` estimate, with maximum speed `4.76e-5`. A five-radius sweep on the same 64² lattice gives a pressure-versus-1/R fit with R²=0.99994 and a through-origin slope 2.79% above the measured planar tension; this is a curvature-law check, not grid refinement. A prescribed-flow planar interface translates 0.993 lattice units versus a one-unit analytic shift, with maximum profile error 0.00261; this checks phase transport only. A bulk shear wave also converges to the analytical Navier--Stokes decay at orders 2.008 and 1.998 on 16², 32², and 64² grids. That verifies bulk viscosity under grid refinement, not kinetic interface convergence. Static variable-density drops remain bounded through a resolved density ratio of about 800 and conserve phase mass. For the nominal 833.33:1 material pair, a geometrically similar 64²/96²/128² pressure-resolution sensitivity sweep reduces relative Laplace-pressure error from 13.67% to 9.92% to 2.96%; only the 128² case passes the 5% pressure gate. Pressure-jump drift over 200 steps falls from 11.83% to 7.62% to 0.62%, and radial-shell zero-crossing movement remains negligible. These results show resolution sensitivity but are not a formal continuum convergence proof and do not identify the cause of finite-grid pressure drift. Evidence is in `increment_results/two_phase_lbm_pressure_resolution/two-phase-lbm-pressure-resolution-20261202T045038Z/`. A 64² equal-density capillary-relaxation case also evolves a weak ellipse toward a circle over 100 steps, while a pressure-balanced circle remains nearly round; this validates one equal-density capillary response, not high-density dynamic flow. Evidence is in `increment_results/two_phase_lbm_capillary_relaxation/two-phase-lbm-capillary-relaxation-20261202T050400Z/`. The saturated zero-pressure initialization previously crossed `phi=1` after 12 steps. Formal kinetic interface convergence, dynamic high-density-ratio stability, high-density capillary flow, wetting, and an independent physical dam-break comparison remain unvalidated. The D1Q3 hybrid transport/collision work remains a separate reduced model. The recovered parent QLBM two-phase proxy also remains untouched; neither model is claimed to implement the other's closure.

The D2Q9 backend also has a freely evolving curved-interface translation check at equal density and resolved density ratio near 800. Each radius-12 drop is initialized with uniform velocity and evolved for 20 steps without resetting flow. Center shifts closely match analytic translations; phase mass is conserved. The equal-density relative global-momentum error is `6.1e-14`, while high-density cases across speeds `0.01`–`0.1` show `1.23e-6`–`1.33e-6`, above the strict `1e-8` gate. Changing phase mobility by 100× at fixed phase relaxation time barely changes the residual. Scaling surface tension by `0.1`, `1`, and `10` at fixed interface width changes relative error to `1.258e-7`, `1.253e-6`, and `1.310e-5`; this implicates capillary force/pressure compensation without identifying a specific term. A geometrically similar interface-resolution sensitivity sweep on 64², 96², and 128² reduces relative momentum error from `1.253e-6` to `4.116e-7` to `1.762e-7`, but does not establish formal continuum convergence or exact finite-grid momentum conservation. Evidence: `increment_results/two_phase_lbm_drop_translation/two-phase-lbm-drop-translation-20261202T041931Z/` and `increment_results/two_phase_lbm_momentum_convergence/two-phase-lbm-momentum-convergence-20261202T044451Z/`.

## 4×4 dam-break decision

The recovered 4×4 proxy starts with liquid in a 3×2 block and gas in the remaining ten sites. It has only four lattice nodes along either axis; there is one gas row below the liquid block and two gas columns beside it. The interface thickness in lattice nodes is uncalibrated. A diffuse interface, near-interface gradients, phase bulk, and wall effects cannot be separated or checked under grid refinement on this domain. The existing proxy also uses a low density contrast, simplified recoloring and forcing, and no calibrated capillary stress. Calling its motion a resolved water/air dam break would overstate what it computes.

Do not increase the grid and label the result a dam-break validation yet. For the newer phase-field kinetic backend, these gates mean a bounded order parameter and positive mixture density; individual `g_i` and `h_i` populations are signed and are represented with the explicit sign bit. The recovered nonnegative phase-population candidate has separate positivity requirements. Before a dam-break grid is selected, require:

1. A stationary planar interface with conserved phase mass, a bounded phase field, positive density, and negligible spurious velocity.
2. Static curved drops whose pressure jump converges to `Δp=σ/R` under spatial refinement for a declared surface tension `σ`.
3. Measured interface width and bulk regions that remain distinct as resolution increases, plus stable phase transport and wall-wetting/contact-angle checks.
4. An independent classical dam-break comparison with declared initial/boundary conditions and convergence of mass, front position, and height-time observables.

The continuum model has passed a static planar/drop force-balance check under spatial refinement. The phase-field population LBM has passed planar, equal-density drop, and bounded high-density static-drop checks. One 128² high-contrast static drop passes the 5% Laplace-pressure tolerance, while 64² and 96² cases fail; this is resolution sensitivity, not a formal grid-convergence result. An equal-density elliptical drop relaxes under capillary forcing at one grid resolution, but dynamic high-density stability and capillary flow remain open, as do wetting and a full kinetic interface convergence study. Do not select a dam-break grid or describe a larger-grid run as dam-break validation until the population model passes its remaining gates. No validated dam-break output exists.

## Execution boundary

The ideal Qiskit Statevector experiment supplies a finite-shot simulator loop with classical collision, state preparation, streaming, count reconstruction, and global-moment correction between steps. A device run would additionally require target-aware synthesis, hardware readout/error handling, and QPU execution; none has occurred. The next state is classically calculated and re-prepared between circuit calls. No continuous full-state quantum evolution or quantum advantage is claimed here.
