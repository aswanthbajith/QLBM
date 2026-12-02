# New two-phase solver: model, timestep, and validation boundary

## Scope

`two_phase_solver.py` is the first complete, executable timestep for a new
one-fluid, diffuse-interface model. It is a classical NumPy reference backend
for developing the hardware-oriented solver. It does not modify or reproduce
the parent QLBM implementations, and it is not yet a quantum-circuit timestep.
The model currently uses periodic boundaries, an explicit first-order time
update, and periodic Fourier derivatives. There is no wall wetting/contact-angle
model, validated gravity-driven interface benchmark, or physical QPU execution
in this milestone.

The independent small-grid oracle in `two_phase_reference.py` evaluates the
same discrete equations using direct scalar DFT sums and a dense pressure
solve. Its deliberate 16-cell cap prevents accidentally treating this
verification path as a larger-grid fluid benchmark.

## Continuum model

The order parameter is `phi ∈ [-1, 1]`: `+1` is liquid and `-1` is gas. The
liquid volume fraction is `alpha_l=(1+phi)/2`; it is not the liquid mass
fraction. Density and dynamic viscosity are linearly blended by volume:

```text
rho(phi) = rho_l*(1+phi)/2 + rho_g*(1-phi)/2
eta(phi) = eta_l*(1+phi)/2 + eta_g*(1-phi)/2
```

The free-energy functional and its variational chemical potential are

```text
F[phi] = integral [ A/4*(phi^2-1)^2 + kappa/2*|grad(phi)|^2 ] dV
mu     = A*phi*(phi^2-1) - kappa*laplacian(phi).
```

For a resolved planar equilibrium profile, this parameterization gives
`phi=tanh(x/sqrt(2*kappa/A))`, characteristic width
`W=2*sqrt(2*kappa/A)`, and surface tension
`sigma=(2*sqrt(2)/3)*sqrt(A*kappa)`. These are continuum parameter relations,
not a claim that the current grid resolves the interface.

The phase equation is conservative Cahn--Hilliard:

```text
div(u) = 0
partial_t(phi) + div(phi*u) = M*laplacian(mu).
```

Since density depends on `phi`, phase diffusion also induces a mixture mass
flux. Let `s_rho = (rho_l-rho_g)/2` and
`J_rho = -s_rho*M*grad(mu)`. Then

```text
partial_t(rho) + div(rho*u + J_rho) = 0
partial_t(rho*u) + div((rho*u + J_rho) outer u)
    = -grad(p) + div(eta*(grad(u)+grad(u)^T)) - phi*grad(mu) + rho*g.
```

The `J_rho outer u` term is required by the conservative variable-density
momentum balance. Omitting it would make phase diffusion inconsistent with
mixture momentum transport. The capillary force `-phi*grad(mu)` is the
free-energy force; it is not the old recoloring or drag impulse.

For the periodic discrete momentum update, the capillary term is evaluated as
the divergence of the Korteweg stress
`kappa*(|grad(phi)|^2 I - grad(phi) outer grad(phi))`. In the continuum this
differs from `-phi*grad(mu)` by a scalar gradient, which is absorbed into the
pressure. The stress-divergence form makes the discrete domain-integrated
internal capillary force vanish under the periodic Fourier derivative, even
when nonlinear products alias. The 4x4 check verifies only this global
conservation identity; it does not verify a resolved interface force balance.

## One complete discrete timestep

Given `(phi^n, u^n)`:

1. Evaluate `mu^n`, density, viscosity, and periodic Fourier derivatives.
2. Advance `phi` by explicit Euler using conservative phase advection and
   Cahn--Hilliard diffusion. Reject a step that leaves `[-1,1]`; never clip it.
3. Recompute `rho^(n+1)` from the new order parameter.
4. Form conservative advective momentum flux, including `J_rho`, viscous
   stress divergence, conservative Korteweg capillary stress, and gravity;
   update provisional momentum and divide by `rho^(n+1)`.
5. Solve the variable-coefficient periodic pressure equation
   `-div((1/rho^(n+1))*grad(p^(n+1))) = -div(u*)/dt` with preconditioned
   conjugate gradients. The Fourier preconditioner approximates the operator
   by `-mean(1/rho)*laplacian` and uses the solver's zero/Nyquist-mode gauge.
   Subtract the mean pressure to fix the constant periodic gauge.
6. Project `u^(n+1)=u*-(dt/rho^(n+1))*grad(p^(n+1))`, retain the zero-mean
   pressure as a diagnostic field, and report phase/mass balance, pressure
   residual, and maximum divergence.

Spatial derivatives use Fourier wave numbers on a periodic rectangle. The
even-grid Nyquist derivative is set to zero so real fields retain conjugate
symmetry. The update is explicit and first order in time; the code does not
apply nonlinear spectral dealiasing and does not claim unconditional stability
or free-energy monotonicity. The caller must choose `dt` and resolution from
stability, accuracy, and convergence studies.

The variable-density pressure projection was checked on one static radius-12
drop at nominal density ratio `1000:1.2` on 64², 128², and 256² grids. The
pressure jump agrees with an independent radial diffuse-Korteweg stress
integral within `1.92e-5`; the three-grid pressure spread is `2.73e-5`. The
preconditioned solve reaches residuals below `1e-10` in 180, 208, and 228
iterations, and maximum speed stays below `6.83e-11`. This is a static,
periodic continuum result for one geometry and material pair. It does not
validate quantitative dynamic high-density capillary behavior, kinetic-LBM
behavior, wetting, or a dam-break case. Reproduce it with
`python3 two_phase_solver_density_contrast_validation.py`.

The complete continuum timestep was also advanced for ten consecutive steps
on a 4×4 smooth periodic field and compared at every step with the independent
scalar direct-DFT/dense-pressure reference. Density ratios were 1:1, 10:1,
100:1, and 833.33:1, with equal kinematic viscosity 0.01 and gravity
`(0,-0.003)`. Maximum trajectory differences were zero in phase,
`3.56e-17` in velocity, and `1.20e-9` in pressure; maximum projected
divergence was `1.04e-16`, and maximum phase/mixture mass error per step was
`2.85e-14`. This is a trajectory implementation cross-check on a smooth
four-by-four field, not a resolved-interface accuracy or convergence result;
the independent reference is limited to 16 cells. Reproduce it with
`python3 two_phase_solver_trajectory_validation.py`. Raw fields and the report
are in
`increment_results/two_phase_solver_trajectory/two-phase-continuum-trajectory-20261202T062919Z/`.

A separate freely translating drop was advanced for 100 steps on 64² at
`dt=0.05` and effective density ratio `799.93`, with no velocity reset between
steps. At uniform velocity `(0.1,0)`, the drop moved `0.49999996` cells versus
the analytic `0.5`; maximum profile error was `1.57e-4`, relative total
physical-momentum drift was `1.54e-15`, and maximum projected divergence was
`5.81e-13`. This validates uniform-velocity transport of one high-density
continuum drop; the separate qualitative capillary-response check below does
not establish quantitative transient accuracy, gravity, wetting, dam-break,
or kinetic-LBM behavior. Reproduce it with
`python3 two_phase_solver_high_density_advection_validation.py`.

A mobility-zero, 100-step continuum capillary check was run on 64² at nominal
density ratio `833.33:1` (effective initial ratio `799.94`) and `dt=0.2`.
Density and dynamic viscosity were scaled together while preserving equal
kinematic viscosity `0.01`; this is not a water-air material calibration.
The ellipse's covariance aspect ratio decreased by `2.91e-4` and its free
energy decreased by `8.92e-5`. An equal-area circular control stayed round
to `2.89e-15`; total momentum change was below `9.7e-17`, maximum divergence
was below `2.2e-12`, and both pressure solves stayed below `1.0e-10`
residual. Phase and mixture mass errors remained within the recorded
roundoff-scale gates, and both phase fields remained bounded. This is a
qualitative hydrodynamic capillary shape response with zero Cahn--Hilliard
mobility. It uses one grid, one ellipse and one circular control, and has no
independent time-resolved transient oracle or spatial-convergence study. It
does not validate the separate D2Q9 kinetic solver, calibrated physical
parameters, wetting, or dam-break dynamics. Reproduce it with
`python3 two_phase_solver_capillary_relaxation_validation.py`; raw fields and
the gate report are in
`increment_results/two_phase_solver_capillary_relaxation/two-phase-capillary-relaxation-20261202T054427Z/`.

## Kinetic D2Q9 timestep

`two_phase_lbm.py` is the new two-distribution kinetic implementation. It is
currently a periodic, low-Mach, single-relaxation-time (BGK) solver in lattice
units (`dx=dt=1`). It supports linearly blended density and dynamic viscosity.
The pressure distribution is `g_i` (`state.flow`); the order-parameter
distribution is `h_i` (`state.phase`). Define

```text
rho(phi) = rho_l*(1+phi)/2 + rho_g*(1-phi)/2
eta(phi) = eta_l*(1+phi)/2 + eta_g*(1-phi)/2
nu(phi) = eta(phi)/rho(phi)
phi = sum_i h_i
p   = cs^2 * sum_i g_i = (p_h + kappa*|grad(phi)|^2)/rho
p_h = rho*p - kappa*|grad(phi)|^2
u   = sum_i c_i*g_i + F/(2*rho)
J   = (rho_l-rho_g)/2 * M*grad(mu)
```

The force is split into the pressure-density, capillary, viscosity-density,
diffusion-momentum, and body-force corrections:

```text
F_p   = -p*grad(rho)
F_s   = kappa*div(|grad(phi)|^2 I - grad(phi) outer grad(phi))
F_nu  = nu*(grad(u)+grad(u)^T) dot grad(rho)
F_m   = J dot grad(u)
F_g   = rho*g_body
F     = F_p + F_s + F_nu + F_m + F_g
a     = -grad(p) + div(nu*(grad(u)+grad(u)^T)) + F/rho.
```

In this kinetic section, `J=s_rho*M*grad(mu)=-J_rho`; the sign difference is
because the kinetic source uses the momentum-flux correction after moving the
diffusive flux term to the force side of the equation.

The momentum equilibrium and Guo-type force source are

```text
g_i^eq = w_i * [ p/cs^2 + (c_i.u)/cs^2
                 + (c_i.u)^2/(2*cs^4) - u^2/(2*cs^2) ]
G_i = w_i/rho * [ (c_i.F)/cs^2
       + ((c_i.u)*(c_i.(F-grad(p))) - cs^2*u.(F-grad(p)))/cs^4 ].
```

For `i != 0`, the phase equilibrium is

```text
h_i^eq = w_i*gamma*mu + w_i*phi*[ (c_i.u)/cs^2
            + (c_i.u)^2/(2*cs^4) - u^2/(2*cs^2) ]
h_0^eq = phi + (w_0-1)*gamma*mu - w_0*phi*u^2/(2*cs^2)
H_i = w_i*phi*(c_i.a)/cs^2.
```

The mappings are `M=gamma*cs^2*(tau_h-1/2)` and
`tau_g(x)=1/2+nu(phi(x))/cs^2`. Both distributions perform BGK collision
with the source prefactor `(1-1/(2*tau))`, then stream each direction to its
periodic neighbor. A fixed-point iteration reconstructs velocity because the
variable-density source includes velocity-gradient corrections. This is the
whole classical kinetic timestep. The velocity is low-Mach/weakly incompressible
through the pressure distribution; unlike the continuum reference above, this
LBM path does not solve a separate pressure Poisson projection.

The kinetic equilibrium/source structure follows the phase-field LBM equations
in [Zhang, Guo, and Li (2019)](https://arxiv.org/abs/1812.02459), specialized
here to single-relaxation-time and periodic boundaries. The code includes
density-gradient, capillary, viscous, and diffusive-momentum force corrections.
The published method uses MRT relaxation and also adds phase-profile/flux
corrections and filtering for large density ratios. Those features and their
published benchmark validation are **not** claimed as implemented here. Static
equilibrium boundedness is checked through an effective density ratio near
800. One geometrically similar 128² static-drop case passes the 5% discrete
Laplace-pressure tolerance, while 64² and 96² cases fail; this is one
resolution-sensitivity result, not general high-contrast accuracy. Dynamic
high-density stability remains unestablished.

Each D2Q9 step also records the domain-integrated physical momentum
`P=sum_x rho(phi)*u`, its pre/post-step values, the one-step gravity impulse
`I_g=sum_x rho(phi^n)*g` (with `dt=1`), and the residual
`R=P^(n+1)-P^n-I_g`. This residual is reported without correction or a pass
threshold. It is a whole-step budget discrepancy, not a direct measurement of
the sum of internal forces: streaming, phase-density evolution, and discrete
force coupling all contribute to the realized `rho*u` update. The independent
scalar reference computes the same quantities separately, and a uniform-
gravity equilibrium test checks the expected external impulse. These
diagnostics do not establish global momentum conservation for arbitrary
interfaces; the high-density translating-drop studies still show
resolution-dependent residuals.

`two_phase_lbm_reference.py` performs collision and pull-streaming with scalar
loops and an independent D2Q9 stencil. Tests compare all 18 post-step
populations on the 4x4 grid for density ratios 1, 10, 100, and 833.33, both for
a single step and for a ten-step smooth weak-composition trajectory. Across the
ten-step cases, maximum flow-population difference is `5.47e-19` and maximum
phase-population difference is `5.00e-16`. The reference is intentionally
limited to 16 cells. This checks repeated implementation consistency and mass
accounting; it does not show that the 4x4 grid resolves an interface, that BGK
is stable for developed high-contrast flow, or that continuum NSCH and LBM
paths converge to one another.

For capillary-equilibrium initialization, `capillary_pressure_balance(phi,
params)` solves for the transformed pressure potential `q=rho*p`, then returns
`p=q/rho`. With variable density it refines the pressure using the discrete
least-squares equation `grad(p)+p*grad(log(rho)) ~= F_capillary/rho`; its
diagnostics report the remaining force residual. This helper rejects body
force and does not change the LBM timestep. Checkerboard/Nyquist modes and the
discrete product-rule residual remain. The physical hydrodynamic pressure for
bulk Laplace checks is recovered as `p_h=rho*p-kappa*|grad(phi)|^2` by
`physical_pressure`. A 64x64 planar slab with equal densities remained
stationary for 200 steps: the two zero crossings did not move, maximum speed
was `3.36e-19`, and total phase-mass error was `7.11e-15`.

A circular drop with radius 12 and bulk amplitude 0.99 was initialized using
that pressure field and run for 200 steps at density ratio 1:1, `tau_phase=0.8`,
and the parameters saved in the validation report. It remained inside
`[-1,1]`, with total phase-mass error `-4.55e-13`, maximum Mach `8.25e-5`, and
maximum speed `4.76e-5`. The final pressure jump was `0.00135715`; the
single-interface mechanical tension measured with the same D2Q9 gradient
stencil gives `sigma/R=0.00132008`, a `2.81%` difference. The pressure jump
spread over steps 50, 100, 150, and 200 was `0.278%`. Evidence is in
`increment_results/two_phase_lbm_interface/two-phase-lbm-interface-20261202T025841Z/`.

This is one equal-density static case at one lattice resolution. The saturated
drop started from zero pressure in the earlier exploratory run crossed `phi=1`
after 12 steps; the pressure-balanced initialization and bulk headroom above
are material assumptions of this successful case. Dynamic high-density-ratio
stability, spatial convergence of the kinetic pressure jump, dynamic interfaces,
wetting, and dam-break behavior remain unvalidated. The separate static
density-contrast check below identifies where the pressure accuracy degrades.

## Kinetic Laplace-pressure radius sweep

The D2Q9 static-drop check was extended to radii `R=10,12,14,16,18` on a
single periodic 64x64 lattice, with 200 steps per drop. All runs stayed within
`[-1,1]`, conserved total phase mass to at most `9.1e-13`, and had maximum
speed at most `5.86e-5`. The measured pressure jumps differ from the discrete
planar-stencil `sigma/R` values by `3.63%`, `2.81%`, `2.32%`, `1.99%`, and
`1.78%`, respectively. A linear fit of pressure jump against `1/R` has
`R^2=0.999941`; its through-origin slope is `2.79%` above the independently
measured discrete planar tension. The decreasing relative error is consistent
with finite diffuse-interface curvature effects.

The data and radius-specific fields are in
`increment_results/two_phase_lbm_laplace/two-phase-lbm-laplace-20261202T032004Z/`.
This is a radius sweep at one lattice spacing, not spatial grid refinement.
It remains an equal-density equilibrium check and does not establish
high-density-ratio stability, dynamic interface transport, or wetting.

## Prescribed-velocity interface transport check

A periodic planar slab with two interfaces was advected at constant velocity
`u=(0.05,0)` for 20 D2Q9 steps on 64x64. The analytic translation is one
lattice unit. Both measured zero crossings moved `0.99298` lattice units; the
maximum row-profile error against the analytically shifted tanh profile was
`0.00261`. The velocity remained uniform to machine precision and total
phase-mass error was `-8.88e-14`; the maximum Mach number was `0.0866`.
Evidence is in
`increment_results/two_phase_lbm_advection/two-phase-lbm-advection-20261202T034344Z/`.

This checks Cahn--Hilliard phase transport under a prescribed uniform flow. It
does not validate capillary-driven motion, variable-density pressure coupling,
curved-interface deformation, wall wetting, or a coupled hydrodynamic benchmark.

## Coupled translating-drop check

Two pressure-balanced, radius-12 circular drops were initialized at uniform
velocity `u=(0.05,0)` and evolved without resetting the flow for 20 steps on
64x64. At equal density, the center moved `1.00015` lattice units against the
analytic translation of `1.0`; maximum and RMS phase errors against the
translated tanh profile were `0.00280` and `0.000386`, and relative global
momentum error was `6.1e-14`. At nominal density ratio `833.33:1`, resolved
initially as `799.93:1`, translation error was `2.03e-4` lattice units and
maximum profile error was `0.00261`; phase and mixture mass were conserved.
However, relative global momentum error was `1.253e-6`, above the declared
`1e-8` conservation gate, so this high-density case fails that gate. Both cases
remain bounded and below Mach `0.087`. The test checks controlled uniform
translation only; it does not establish capillary-driven high-density flow,
interface grid convergence, wetting, or QPU execution. Evidence is in
`increment_results/two_phase_lbm_drop_translation/two-phase-lbm-drop-translation-20261202T041603Z/`.
The same report varies phase mobility from `1e-5` to `1e-3` while holding
`tau_phase=0.8`; relative global-momentum error remains between
`1.2532765e-6` and `1.2532887e-6`. This suggests the residual is not primarily
set by phase mobility, but does not identify the responsible hydrodynamic
discretization term. Varying translation speed from `0.01` to `0.1` gives
relative momentum errors from `1.23e-6` to `1.33e-6`; the absolute drift grows
roughly with speed. At density ratio near 800 and speed `0.05`, the summed
unweighted first moment of `g_i` changes by `-0.01168`, while physical mixture
momentum `sum(rho*u)` changes by `+0.02968`. The pressure distribution's first
moment represents velocity, not physical momentum, so these measurements are
not interchangeable. This is evidence of a velocity-dependent discrete
residual, not yet a validated error law. The raw populations are saved in
`drop_translation_fields.npz`.
Scaling bulk and gradient energy together preserves interface width while
scaling surface tension. For the high-density drop at speed `0.05`, surface-
tension scales `0.1`, `1`, and `10` produce relative physical-momentum errors
`1.258e-7`, `1.253e-6`, and `1.310e-5`. This near-linear response implicates
capillary-force or pressure-compensation discretization, but does not identify a
particular term. Evidence for the speed, mobility, and tension sweeps is in
`increment_results/two_phase_lbm_drop_translation/two-phase-lbm-drop-translation-20261202T041931Z/`.

## High-contrast moving-drop resolution sensitivity

The 20-step freely translating drop was repeated on 64², 96², and 128² grids.
Drop radius and interface width were increased in proportion to grid size;
bulk and gradient energies were scaled inversely/directly so analytical
surface tension and the radius-to-interface-width ratio stayed fixed. The
resolved density ratio remained about 799.93. Relative physical-momentum
errors were `1.2533e-6`, `4.1160e-7`, and `1.7621e-7`; translation errors were
`2.03e-4`, `7.69e-5`, and `3.94e-5` lattice cells. The pairwise observed error
orders were about `2.75` and `2.95` for this particular rescaling. All reported
phase/mass, profile, Mach, and finite-resolution momentum thresholds passed.

This supports the earlier momentum drift being resolution-sensitive, but it
does not make the finite-grid method exactly momentum-conserving or establish
a formal continuum convergence order: the lattice time/space mapping and
collision model were held fixed. The strict `1e-8` momentum gate still fails
at 64², and this moving-drop check is not a capillary-driven-flow or QPU test.
The reproducible script and raw fields are in
`two_phase_lbm_momentum_convergence_validation.py` and
`increment_results/two_phase_lbm_momentum_convergence/two-phase-lbm-momentum-convergence-20261202T044451Z/`.

## Equal-density capillary-driven shape relaxation

A circular and a weakly elliptical drop were evolved on 64² for 100 steps at
equal density. The ellipse starts at principal-axis ratio `1.08333` and reaches
`1.07751`; its discrete free energy decreases by `0.001014`, the maximum speed
is `0.001454`, phase mass error is below `5e-13`, and maximum Mach is
`0.00252`. A pressure-balanced circular control retains aspect ratio
`1.0000015` with maximum speed `1.03e-4`. Two mobilities, `1e-6` and `1e-4`,
at fixed `tau_phase=0.8` give nearly identical ellipse relaxation. This supports
a capillary-driven hydrodynamic response for this equal-density case, but the
aspect ratio is a second-moment diagnostic rather than an analytic transient
solution.

This is one grid and one drop shape; it does not validate dynamic high-density
interface motion or provide spatial convergence. The reproducible script and
raw fields are in
`two_phase_lbm_capillary_relaxation_validation.py` and
`increment_results/two_phase_lbm_capillary_relaxation/two-phase-lbm-capillary-relaxation-20261202T050400Z/`.

## Variable-density static-drop check

The same 64x64, radius-12 drop was run for 200 steps at nominal density ratios
`10:1`, `100:1`, and `1000:1.2` (833.33:1). The bulk dynamic viscosities were
scaled with density to keep each phase's kinematic viscosity at `0.1`. With
bulk phase amplitude `0.9999`, the resolved density ratios were approximately
`9.99`, `99.50`, and `799.65`. All three cases remained bounded, conserved
phase mass to printed precision, and had maximum speed no greater than
`1.08e-5`.

Pressure accuracy did not pass the same gate at all ratios. Using the physical
pressure `p_h`, a discrete planar tension measured at the same phase amplitude,
and the Laplace estimate `sigma/R`, relative errors were `3.42%`, `9.06%`, and
`13.67%`. Thus this run verifies bounded static equilibrium at high density
contrast, while exposing a growing pressure-balance error. It does not validate
high-density dynamic flow or a pressure-accurate high-contrast interface.
Raw fields and the case-by-case report are in
`increment_results/two_phase_lbm_density_ratio/two-phase-lbm-density-ratio-20261202T035319Z/`.
The report also compares initialized and final pressure jumps. Across 200 steps
they changed by `0.59%`, `6.92%`, and `11.83%`; the radial-shell mean zero
crossing shifted by at most `7.2e-5` lattice units, while total phase mass was
unchanged. This makes resolved radial interface motion an unlikely explanation
for the pressure drift in these cases, but does not identify which part of the
discrete force/collision update causes it or prove the full interface shape is
stationary.

## High-density static-drop pressure resolution sensitivity

The nominal `833.33:1` material pair (resolved ratio about `799.93:1`) was
repeated on 64², 96², and 128² grids with geometrically similar drops. Bulk and
gradient energies were scaled to keep the analytical surface tension and
radius/interface-width ratio fixed. After 200 steps, relative errors against
the measured discrete planar `sigma/R` reference were `13.67%`, `9.92%`, and
`2.96%`; initialized-to-final pressure-jump drift was `11.83%`, `7.62%`, and
`0.62%`. All three cases remained bounded, conserved phase and mixture mass,
and had maximum speed below `2.4e-6`. The 128² case passes the declared 5%
Laplace-pressure tolerance for this one material pair and drop geometry. The
64²/96² failures remain part of the result.

This is resolution-sensitivity evidence with fixed lattice time/space mapping,
not a formal continuum convergence order. It does not validate capillary-driven
flow, arbitrary drop radii, dynamic high-density stability, or wetting. Raw
fields and metrics are in
`increment_results/two_phase_lbm_pressure_resolution/two-phase-lbm-pressure-resolution-20261202T045038Z/`.

## Exploratory high-density capillary dynamics probe

The unmodified SRT D2Q9 path was also run from rest on a 64² ellipse at nominal
density ratio 833.33:1 and effective initial ratio 799.93. Four cases
preserved the initial interface width while varying the free-energy scale
(0.1 or 0.03 of the base coefficients) and equal liquid/gas kinematic
viscosity (0.1 or 0.3). All four runs stopped when the streamed phase
populations reconstructed a value outside [-1,1], after 15–21 completed
steps; the maximum Mach number before rejection ranged from 2.02e-4 to
9.25e-4. No phase clipping was applied. These are exploratory failures, not
a capillary-flow validation or a controlled physical-parameter sweep; the
dimensionless capillary and inertial times differ between cases. The probe
does not implement or test the paper's profile/flux-corrected phase step, MRT
collision, or selective filtering. Reproduce the recorded cases with
python3 two_phase_lbm_high_density_capillary_probe.py. The last completed
fields and exception reports are in
increment_results/two_phase_lbm_high_density_capillary_probe/two-phase-lbm-capillary-probe-20261202T061417Z/.

## Bounded capillary response at reduced effective density contrast

A separate 64² strict-SRT run completes 200 steps for an ellipse released
from rest, with a matched pressure-balanced circular control. The material
parameters imply a nominal liquid-to-gas density ratio of 833.33:1. The
successful initial phase amplitude is 0.99, however, so the realized initial
effective density ratio is only 160.63:1. The ellipse aspect ratio decreases
from 1.083333 to 1.076868 and the stated discrete free energy decreases by
`6.15e-5`; phase-mass error is zero and relative global-momentum error is
`4.96e-18`. Maximum Mach is `0.001285` and maximum divergence is
`1.75e-4`. The pressure-balanced circle remains at aspect ratio 1.00000271
with maximum speed `1.34e-4`.

One step on the same 64² ellipse agrees with the independent scalar-loop
implementation within `1.85e-19` for flow populations and `4.45e-16` for
phase populations. This is a same-equation implementation check, not an
independent dynamic hydrodynamic oracle. A short sensitivity scan shows that
the near-pure `0.9999` phase amplitude (effective ratio `799.93:1`) fails after
16 steps; amplitude `0.999` (effective ratio `588.10:1`) fails after 23. Six
phase-relaxation settings at fixed mobility all fail after 14–16 steps at the
`0.9999` amplitude. Reducing amplitude to 0.99 completes 200 steps but also
reduces the realized contrast. The study has one grid and one parameter set;
it is not a resolution-convergence result or a validated nominal-833:1 dynamic
case. Reproduce it with `python3 two_phase_lbm_high_density_capillary_validation.py`.
The report and fields are in
`increment_results/two_phase_lbm_capillary_contrast/two-phase-lbm-capillary-contrast-20261202T090155Z/`.

## Optional global phase-bound projection experiment

The strict D2Q9 timestep still rejects an out-of-range order parameter by
default. An optional `phase_bounds_policy="mass_conservative_l2"` was added
for controlled stability experiments. After streaming, it solves

```text
minimize 0.5 * sum((phi_projected - phi_streamed)^2)
subject to lower <= phi_projected <= upper
           sum(phi_projected) = target phase mass,
```

with
`phi_projected = clip(phi_streamed - lambda, lower, upper)`. Bisection finds
the one global multiplier `lambda` in 64 iterations. The bounds include an
adaptive roundoff margin of at most `1e-12` when the target mass permits it.
The population update adds `W_i*(phi_projected-phi_streamed)` and uses only
the rest population to remove the final floating-point reconstruction
residual. This correction preserves the zeroth and first phase-population
moments, but changes local phase populations and higher kinetic moments. The
global multiplier couples all cells; it is nonlocal classical work, not a
local collision, phase flux, or quantum circuit. The default remains strict
rejection.

The discrete D2Q9 free energy used to report the projection's energy change is
`sum[A/4*(phi^2-1)^2 - kappa/2*phi*L_D2Q9(phi)]`; the symmetric periodic
stencil makes its variational derivative equal the implemented chemical
potential. The energy diagnostic does not imply that the global projection is
energy dissipative at every step.

On 64², four nominal-833.33:1 ellipse experiments completed 100 steps with
bounded phase. The maximum Mach number was `0.00135`; total phase-mass errors
were at most `1.85e-11`. The projection activated 24–84 times per 100-step
trajectory. Every ellipse's aspect ratio and recorded discrete free energy
decreased, while an equal-area circular control remained round to
`2.22e-16`. The table records the projection's cumulative energy contribution
separately because it contributes to the measured trajectory:

| Case | Projection calls | Aspect-ratio change | Total free-energy change | Sum of projection energy changes | Maximum point correction |
|---|---:|---:|---:|---:|---:|
| `sigma_0p1_nu_0p1` | 84/100 | -1.968e-3 | -4.238e-5 | -1.388e-5 | 1.76e-4 |
| `sigma_0p03_nu_0p1` | 76/100 | -5.899e-4 | -3.063e-6 | -3.583e-7 | 4.33e-5 |
| `sigma_0p1_nu_0p3` | 65/100 | -1.652e-3 | -3.052e-5 | -2.439e-6 | 9.98e-5 |
| `sigma_0p03_nu_0p3` | 24/100 | -4.963e-4 | -2.583e-6 | -2.675e-8 | 1.86e-5 |

The separate ten-step 4x4 vectorized-versus-scalar comparison agrees within
`4.67e-15` for phase populations and `1.82e-19` for flow populations; the
strict policy rejects its constructed overshoot, and the optional projection
activates six times. A further 20-step 64x64 implementation cross-check on
the first ellipse agrees within `3.89e-15` for phase populations and
`4.04e-17` for flow populations, with identical projection activation on all
steps (four activations). The scalar reference retains its 16-cell default
cap; the validation explicitly raises that limit to 4,096 cells for this
cross-check. This compares two implementations of the same discrete model and
does not validate the capillary physics or the remaining 80 steps. A continuum
NSCH run did not provide an independent high-density transient oracle for
these parameters: the explicit `dt=1` attempt left phase bounds on step 7,
while the `dt=0.1` attempt stopped after 49 completed steps on the configured
pressure-residual threshold. Therefore the projected 64² response remains
exploratory, not independently validated capillary dynamics. Raw fields and
diagnostics are in
`increment_results/two_phase_lbm_conservative_bounds/two-phase-lbm-conservative-bounds-20261202T073927Z/`;
reproduce with `python3 two_phase_lbm_conservative_bounds_validation.py`.

### Finite-shot effect of the optional projection

One seeded 8,192-shot Qiskit 2.6.2 Statevector run used a uniform `phi=0.99`
4x4 state and nominal density ratio `833.33:1`. The raw decoded phase field
overshot its bound by `0.04027`. After global moment reconciliation, the
projection changed the field by as much as `0.04027` at one cell (L1 change
`0.4014`); the final order parameter differs from the deterministic independent
scalar timestep by up to `0.05874`, and the phase-population error is up to
`0.07445`. The velocity error is `5.01e-7`. The projected output stayed in
bounds and preserved global phase mass within the recorded tolerance. This is
one ideal simulator realization, not a finite-device measurement or a
statistical accuracy guarantee. Its projection executes 64 whole-grid clip
and sum passes (at least 1,024 cell evaluations on this 4x4 grid), which are
classical global work and must be included in any hybrid resource accounting.
Raw counts and each reconstruction stage are in
`increment_results/two_phase_qiskit_projection_sampling/two-phase-lbm-projection-sampling-20261202T071011Z/`;
reproduce with `python3 two_phase_qiskit_projection_sampling_validation.py`
in the documented Qiskit 2.6.2 environment. No backend, noise model, QPU job,
or physical measurement was used.

## Exploratory local profile/flux correction

`LBMParameters.profile_correction_width` enables an optional phase-profile
correction after the D2Q9 Cahn--Hilliard collision/stream step. With
`W=profile_correction_width` and `n=grad(phi)/|grad(phi)|`, its target flux is

```text
J_profile = (|grad(phi)| - 2*(1-phi^2)/W) * n
q         = -M*(grad(mu) dot n)*n
partial_t(phi) = div(J_profile + q).
```

This draws on the fractional-step phase-field method of Zhang, Guo, and Li
(2019), which adds profile and flux corrections to the Cahn--Hilliard update
and uses a separate finite-difference substep. The local implementation here
is a new experiment, not a reproduction of their complete model: it uses the
current SRT D2Q9 hydrodynamics, fourth-order centered gradients, SSP-RK3, a
centered-face conservative local flux limiter, and a corresponding
diffusion-induced momentum transfer. The flux limiter changes the correction
discretization. It bounds only its own substep and cannot repair an already
out-of-bounds streamed phase field. No phase clipping or global projection is
used, and this policy cannot be combined with `mass_conservative_l2`. In the
hybrid path the correction remains a classical finite-difference operation.

The independent loop-based scalar implementation matches an 8×8 one-step
trajectory and verifies phase-mass and local phase-momentum preservation. That
is an implementation cross-check only. On the same 64², nominal-833.33:1
ellipse where strict SRT completes 16 steps, the local profile/flux variant
completes only 7; the eighth post-stream phase field is already outside
`[-1,1]`, so the correction refuses it. This result rules out presenting the
current correction as a high-density stability fix. It has not been validated
for a physical transient, interface convergence, wetting, dam-break, or QPU
execution. Reproduce the comparison with
`python3 two_phase_lbm_profile_flux_validation.py`; source fields and reports
are in `increment_results/two_phase_lbm_profile_flux/two-phase-lbm-profile-flux-20261202T083943Z/`.

The underlying profile and bulk-diffusion correction terms are described in
[Zhang, Guo, and Li (2019)](https://arxiv.org/abs/1812.02459). Their published
fractional-step solver also includes an MRT hydrodynamic model and selective
filtering, which are not part of this experiment.

## Experimental mass-conservative flux bounds policy

`phase_bounds_policy="mass_conservative_flux"` is a separate, opt-in
stabilization experiment. It first computes the same global mass-constrained
box target as `mass_conservative_l2`. For the zero-mean increment
`delta_phi=phi_target-phi_streamed`, it solves the periodic discrete Poisson
problem and forms nearest-neighbor face fluxes `F=grad_d(psi)` such that
`delta_phi=-div_d(F)`. The phase populations receive
`w_i*delta_phi`, which changes their zeroth moment while preserving each
cell's phase first moment. With mixture-density slope
`s_rho=(rho_l-rho_g)/2`, the phase correction implies density flux
`s_rho*F`; a face-averaged velocity transports the corresponding momentum
flux, and the flow populations are re-anchored by a classical force/velocity
iteration.

The target projection and periodic Poisson solve are global classical
operations. Reconstructing the increment as a conservative face update does
not make the target a local kinetic law or establish that this flux is the
physical constitutive Cahn--Hilliard flux. In the hybrid runner, the same
classical correction occurs after logical or sampled streaming; it is not a
quantum operation. Resource reports count active correction steps, projection
bisection iterations, and FFT reconstruction pairs separately from logical
streaming operations.

An independent loop-based implementation uses direct DFT sums for the
periodic Poisson solve. Tests cover zero-mean flux reconstruction, bounded
mass-preserving repair, local phase first-moment preservation, a raw streamed
field whose mixture-density model is negative before correction, and
agreement of the classical and exact-logical paths with the scalar reference.
These are numerical implementation checks, not physical validation.

The 64x64 near-pure `0.9999` ellipse completed 200 steps at nominal material
density ratio 833.33:1 and measured effective initial ratio about 799.93:1.
Its aspect ratio decreased from 1.08333 to 1.07437, discrete free energy
decreased by `8.26e-5`, phase-mass error was `1.4e-12`, relative global
momentum error was `1.51e-16`, and maximum Mach was `0.00134`. The matched
pressure-balanced circle failed on attempted step 11 when maximum Mach reached
`0.883`; it completed only 10 steps. Thus the ellipse-only result is not
evidence of stable high-density capillary dynamics, and the policy is not
promoted as a solver fix. The reproducible probe and fields are in
`increment_results/two_phase_lbm_flux_bounds_probe/two-phase-flux-bounds-amplitude-0p9999-20261202T093217Z/`;
run `python3 two_phase_lbm_flux_bounds_validation.py` to create a fresh,
timestamped copy.

## Kinetic bulk-flow convergence check

The D2Q9 backend also passes a periodic shear-wave viscosity check in the
uniform-composition limit. The experiment uses a unit-square domain with
`dx=1/N` and diffusive scaling `dt=dx^2`, equal phase densities, constant
`phi=0.25`, and lattice kinematic viscosity `nu=0.1` (`tau_flow=0.8`). It
projects the simulated velocity onto the initial sinusoidal shear mode and
compares its decay with the independent incompressible Navier--Stokes solution
`U(t)=U(0)*exp(-nu*(2*pi)^2*t)`. At physical time approximately `0.1`, the
relative amplitude errors for `N=16,32,64` are `1.152e-2`, `2.865e-3`, and
`7.172e-4`; the observed spatial orders are `2.008` and `1.998`. Phase and
mixture mass remain conserved, and the maximum Mach number is below `5.28e-4`.
Raw fields and the report are in
`increment_results/two_phase_lbm_hydrodynamic/two-phase-lbm-shear-20261202T030956Z/`.

This verifies the bulk shear-viscosity limit under refinement. It does not
validate variable-density interface dynamics, kinetic Laplace-pressure
convergence, wetting, a dam-break, or quantum execution.

## Resolved continuum interface check

The continuum spectral backend now has a separate planar-interface and static
drop validation. For bulk coefficient `A=0.01` and gradient coefficient
`kappa=0.0325`, the equilibrium tanh scale is
`xi=sqrt(2*kappa/A)=2.54951`, and the planar surface tension is
`sigma=(2*sqrt(2)/3)*sqrt(A*kappa)=0.0169967`. A periodic 64x64 planar slab
advanced one complete step with unchanged zero crossings, zero velocity and
divergence, and phase-mass error `3.55e-15`; the largest phase-field change
was `1.89e-9`.

A circular drop with radius 12 in a fixed physical 64x64 domain was repeated
at `dx=1`, `0.5`, and `0.25` (64x64, 128x128, and 256x256 grids). The measured
pressure jumps were `0.0014382243`, `0.0014382034`, and `0.0014382043`; their
relative spread was `1.46e-5`. The sharp-interface estimate `sigma/R` is
`0.0014163943`. Since the interface is diffuse and the drop is finite, the
appropriate direct comparison is the independent radial Korteweg-stress
integral `kappa*integral((dphi/dr)^2/r dr)` for the initialized tanh profile,
`0.0014382308`. The three-grid pressure errors against that reference are at
most `1.91e-5`; maximum projected speed is at most `1.35e-9`. Each grid also
conserves phase mass and meets the reported pressure-projection residual.
Raw fields and the full report are in
`increment_results/two_phase_interface/two-phase-interface-20261202T023421Z/`.

This establishes a static interface-force balance for the continuum spectral
backend at density ratio 1:1. The kinetic D2Q9 backend also has bounded
static-drop evidence through a resolved density ratio near 800, but pressure
accuracy degrades at high contrast and no interface grid convergence is shown.
There is one equal-density kinetic shape-relaxation case and an exploratory
high-density continuum shape response. The kinetic model also has one bounded
200-step capillary response at effective density ratio 160.6:1, but not at the
near-pure effective ratio near 800:1 and not against an independent transient
oracle. Wall wetting and dam-break validation remain open.

## Current validation

The focused implementation tests run on 4x4 arrays. They check the variable-density
continuum step against the direct-DFT/dense-solve oracle and the two-distribution
LBM step against the scalar-loop collision/pull-stream reference. They also
check equilibrium/source moment identities, uniform stationarity,
phase-derived mass conservation, the continuum pressure projection, input
domains, strict rejection by default, and the optional mass-constrained KKT
projection against an independent scalar-loop implementation. The continuum model additionally
checks that the implemented chemical potential is the finite-difference
variational derivative of its discrete free energy, that the scalar DFT oracle
gives the same energy, and that zero-velocity Cahn--Hilliard evolution follows
the predicted free-energy dissipation identity. These validate the discrete
thermodynamic equations on smooth small-grid fields; they do not validate the
projected 64² kinetic capillary trajectory. The continuum interface evidence is
described in the preceding section. Run them from
`hardware_qlbm` with
`python3 -m unittest test_two_phase_solver.py test_two_phase_lbm.py test_two_phase_model.py test_two_phase_interface.py test_two_phase_hybrid_sampling.py test_two_phase_quantum_streaming.py -v`.
The recorded base-model run completed 42 tests before the run-interface
addition. The focused run including `test_two_phase_solver_runner.py`
completed 55 tests with one optional-Qiskit skip; the same runner test file
completed all four checks in the isolated Qiskit environment. Run
`python3 two_phase_lbm_conservative_bounds_validation.py` for the optional
projection experiment. In the Qiskit 2.6.2 environment, run
`python3 two_phase_qiskit_projection_sampling_validation.py` to reproduce the
seeded finite-shot comparison and save raw, reconciled, projected, and scalar
reference fields.
Run the resolved-interface workflows with
`python3 two_phase_interface_validation.py` and
`python3 two_phase_lbm_interface_validation.py` to reproduce the continuum and
kinetic interface runs. Run `python3 two_phase_lbm_advection_validation.py`
for the prescribed-velocity interface transport check, and
`python3 two_phase_lbm_hydrodynamic_validation.py` for the kinetic shear-wave
convergence check. Run
`python3 two_phase_solver_density_contrast_validation.py` for the static
high-density continuum pressure check, run
`python3 two_phase_solver_trajectory_validation.py` for the ten-step continuum
trajectory comparison against the independent direct-DFT/dense-solve oracle,
run
`python3 two_phase_solver_high_density_advection_validation.py` for the
high-density translating-drop check, and run
`python3 two_phase_solver_capillary_relaxation_validation.py` for the
qualitative high-density continuum capillary shape-response check. Run
`python3 two_phase_lbm_high_density_capillary_probe.py` to reproduce the
exploratory D2Q9 high-density failure probe and
`python3 two_phase_lbm_high_density_capillary_validation.py` for the reduced-
effective-contrast capillary response, circular control, sensitivity probes,
and scalar implementation check. The scripts
`two_phase_solver_validation.py`,
`two_phase_lbm_validation.py`, `two_phase_lbm_laplace_validation.py`, and
`two_phase_quantum_streaming_validation.py`
write fields and reports to new timestamped directories under
`increment_results/`. The optional Qiskit environment runs
`two_phase_qiskit_streaming_compile.py` and
`two_phase_qiskit_hybrid_validation.py` for generic-basis compilation and
ideal finite-shot feedback.
The continuum report also checks the total periodic momentum budget against
the integrated body-force impulse, in addition to the capillary stress's zero
net internal force.
These checks establish implementation agreement for the declared discrete
steps only.

The focused tests alone do **not** establish physically correct dynamic
high-density-ratio behavior, high-contrast Laplace-pressure accuracy,
contact-angle behavior, dam-break agreement, or physical QPU behavior. The
optional global projection can keep the numerical field bounded, but it is a
classical nonlocal stabilization and has no independent hydrodynamic validation
at 64². The continuum interface check establishes static capillary balance
under grid refinement; the kinetic interface checks remain at one lattice
spacing and include a documented high-contrast pressure-accuracy failure.
Neither is a dam-break benchmark.

## Reproducible local run interface

`two_phase_solver_runner.py` provides one timestep loop around the existing
two-distribution D2Q9 model. Its `run_solver` entry point accepts an initialized
population state, model parameters, a step count, and one explicit mode:

- `classical`: vectorized BGK collision, force update, and periodic streaming.
- `logical_exact`: the same classical collision and force update, direct
  classically known amplitude loading, reversible logical streaming, and
  exact signed-probability decode using NumPy.
- `qiskit_sampled`: the same hybrid split with ideal Qiskit Statevector
  probabilities, finite-shot sampling, classical reconstruction, and
  feedback. It does not use a backend, noise model, or physical QPU.

Each result contains the final populations, per-step conservation/stability
diagnostics, model parameters, and a resource/execution report. The report
states that collision and force evaluation remain classical; it includes
logical qubits, statevector dimension and complex128 memory lower bound where
applicable, logical streaming operations, shot and measurement-bit totals,
and explicit `physical_qpu_jobs=0`, `backend_target=null`,
`noise_model=null`, and `quantum_advantage_claimed=false` fields. General
population state-preparation cost is intentionally marked unestimated; direct
loading from a classically known field is not a scalable preparation
algorithm. `run_independent_reference` advances the separately written
scalar-loop implementation, capped at 16 cells by default. `compare_states`
reports max errors in populations and macroscopic fields and requires matching
step indices.

Example, run from `hardware_qlbm/`:

```python
import numpy as np
import two_phase_lbm as lbm
from two_phase_solver_runner import (
    compare_states,
    run_independent_reference,
    run_solver,
)

params = lbm.LBMParameters()
phi = np.full((4, 4), 0.2)
velocity = np.zeros((4, 4, 2))
initial = lbm.initialize(phi, velocity, params=params)

result = run_solver(initial, params, steps=10, mode="classical")
reference = run_independent_reference(initial, params, steps=10)
print(compare_states(result.state, reference.state, params))
print(result.report["resources"])
```

This API makes the existing timestep runnable and its execution boundary
auditable; it does not close the high-density dynamic-stability or independent
physical-validation gaps described above. A successful scalar comparison
verifies implementation agreement for the same discrete model, not agreement
with an independent hydrodynamic solution.

## Quantum and hybrid boundary

The new D2Q9 kinetic equations and classical collision/streaming step exist.
An ideal finite-shot Qiskit Statevector loop now feeds measured counts through
ten classical feedback steps, and one known post-collision state has a generic
Qiskit preparation/streaming compilation. This is simulator sampling, not
physical device execution.
The current D1Q3 collision and reduced D2Q9 streaming experiments remain
separate and are not silently reused as a full NSCH circuit. In particular,
both new population distributions can be signed, unlike the existing
nonnegative-probability encoding. The variable-density continuum reference
contains a classical pressure projection; the kinetic LBM instead evolves its
pressure distribution and force corrections without that separate Poisson
solve.

A separate logical periodic-streaming map now targets signed flow/phase
populations on rectangular power-of-two grids. It uses L1-normalized
probabilities for population magnitudes, a sign bit, a distribution selector,
four direction bits, and grid-address bits. Independent x/y direction codes
use `2*(log2(Nx)+log2(Ny))` controlled-X operations, with no work ancillas;
the 4x4 map uses eight operations and at most three controls, while the 8x8
map uses twelve operations and at most four controls. A conventional
direction-index encoding uses 24 and 36 operations on those grids,
respectively, with greater control counts. These are logical gate counts, not
native hardware costs. The independent coordinate reference exhaustively
checks all 1,024 4x4 and 4,096 8x8 basis labels, inverse streaming, the full
grid-period return, and complex superpositions. Signed encode/stream/decode
matches coordinate streaming on 8x8. The padded direction labels receive a
reversible extension but are not populated by the encoder.

For one 4x4 post-collision field, Qiskit 2.6.2 compiles the known-state
preparation plus factorized streaming to 6,034 generic-basis gates, including
1,084 CX gates; the separate preparation has 1,008 CX, so the streaming
increment is 76 CX. The direct direction-index baseline uses 7,380 gates / 1,550
CX, with a 576-CX streaming increment. Logical and transpiled
computational-basis probabilities agree with the NumPy reference within
`1.55e-10`. Relative amplitudes are not compared because the operation after
preparation is a basis permutation followed by measurement. This is a
classically known `StatePreparation` example, not general data loading. No
backend target, coupling map, routing, noise, or QPU was used; see
`increment_results/two_phase_qiskit_streaming/qiskit-two-phase-streaming-20261202T023900Z/`.

A separate local topology sweep transpiled the same known-state preparation
and 8-operation streamer under line, ring, and 2x5 grid graphs with identity,
axis-paired, and SABRE layouts. Across 18 circuits, all two-qubit gates
matched their synthetic graph and maximum aligned ideal-state probability
error was `1.2701e-8`, within the `2e-8` check. The grid/SABRE circuit used
1,668 CX at depth 6,673 versus 1,084 generic-basis CX; line/ring results used
2,082–2,154 CX. These counts include known-state preparation, and the CX
delta is a separately transpiled-circuit difference, not a literal SWAP
count. These graphs are synthetic, not device targets; no hardware calibration,
noise, or QPU was used. Full table, layouts, and limits are in
[`TWO_PHASE_QISKIT_TOPOLOGY_STUDY.md`](TWO_PHASE_QISKIT_TOPOLOGY_STUDY.md) and
`increment_results/two_phase_qiskit_topology/two-phase-qiskit-topology-20261202T072901Z/`.

`logical_hybrid_step_exact` connects the LBM stages: classical BGK collision
and force evaluation, direct NumPy amplitude loading, logical periodic
streaming, and exact probability/sign/L1 decoding. On the saved 4x4 case its
phase output agrees with the vectorized classical step within `2.78e-17` and
the independent scalar reference within `8.33e-17`. Iterating this exact
logical step ten times from the same initial state agrees after every step
with the independent scalar-loop reference to maximum absolute errors
`2.17e-18` in flow populations, `2.78e-16` in phase populations, and
`1.78e-15` in the compared diagnostics. On 8x8, a complete logical timestep
agrees with the vectorized update and the explicitly enabled 64-cell scalar
reference within `4.6e-19` flow and `5.6e-17` phase populations. These are
NumPy logical-statevector checks with exact probabilities, not physical
validation. The separate `two_phase_qiskit_hybrid.py` path also feeds ideal
Qiskit Statevector sample counts into the next classical timestep.

The full 200-step 64x64 capillary case was also run in `classical` and
`logical_exact` modes for both the amplitude-0.99 ellipse and its
pressure-balanced circle control. Both modes completed every timestep and
passed the same phase-bound, phase-mass, low-Mach, momentum, ellipse-relaxation,
and circle-symmetry gates. The maximum final phase-population differences
between modes were `8.0e-15` for the ellipse and `8.8e-15` for the circle;
maximum flow-population differences were `7.2e-17` and `3.3e-16`. The 64x64
logical layout reports 18 qubits, a 262,144-entry statevector with a 4 MiB
complex128 storage lower bound, and 24 logical controlled-X operations per
streaming step. Each step still has 73,728 classical population values,
classical collision/force evaluation, and direct loading of a known state.
General state-preparation cost is not estimated. The complete comparison is in
`increment_results/two_phase_lbm_hybrid_capillary/two-phase-lbm-hybrid-capillary-20261202T094623Z/`;
reproduce it with `python3 two_phase_lbm_hybrid_capillary_validation.py`. This
validates the hybrid implementation in the effective-160.6:1 case only. The
logical path is an exact NumPy permutation, not a Qiskit circuit, finite-shot
measurement, or physical QPU result.

If the kinetic populations are encoded as measured probabilities, their signed
values need an explicit sign label (or a validated signed-amplitude readout), a
documented normalization scale, and finite-shot error accounting. At minimum,
a two-distribution D2Q9 address space needs cell address bits, four
direction-code bits, one distribution selector, and signed-value information.
Preparation and readout scale with the number of populations; collision,
chemical-potential/force evaluation, parameter feedback, and re-preparation
are classical in the proposed hybrid loop. Each timestep would therefore be a
classical-update/prepare, quantum-stream, measure, classical-reconstruct loop.
For `Nx×Ny`, a basis-label encoding with one sign bit would need at least
`ceil(log2(Nx))+ceil(log2(Ny))+4+1+1` system qubits. The 4×4 case therefore
has a 10-qubit label register for 288 signed population values (576 possible
sign-labeled basis states, with unused direction codes). Generic-basis
state-preparation and streaming counts have been measured for one known field,
but general state-loading cost, collision gates, measurement/readout overhead,
When enabled, `mass_conservative_l2` adds 64 global clip/sum iterations, or
O(64*Nx*Ny) classical cell work per active step, followed by population
reanchoring. The runner reports applied steps and summed bisection iterations.
The experimental `mass_conservative_flux` adds the same target projection
plus one forward/inverse FFT pair for each active flux reconstruction and a
classical flow-momentum re-anchoring solve. These costs are not quantum gate
counts. Both policies change sampled local phase values, and the flux variant
failed its near-pure pressure-balanced circle control as documented above.
Reconstructing every small
population from finite shots is governed by its probability under the common
L1 normalization `sum(|g_i|+|h_i|)`; low-probability values can dominate
sampling cost. The 8192-shot examples in
`increment_results/two_phase_quantum_streaming/` are ideal multinomial samples,
not noise or hardware results. In the 8x8, 8,192-shot, one-step Qiskit sample,
maximum differences from the scalar update were `0.00544` in flow populations,
`0.06118` in phase populations, `0.06230` in order parameter, and `0.00690` in
velocity. The sample reports physical-momentum residual `(-2.27e-4, 5.73e-3)`;
the deterministic kinetic step reports `(approximately 0, 1.35e-3)`, so the
global population-moment correction does not establish physical-momentum
conservation. The existing 9-qubit single-distribution D2Q9 streaming result is
not the circuit for this two-distribution signed state. The ten-step 4x4 and
one-step 8x8 measured-count feedback runs use ideal Qiskit Statevector sampling
only. Before sampling, the 8x8 Qiskit Statevector probabilities match the
logical NumPy stream within `6.51e-10` (declared tolerance `2e-8`); the ten-step
4x4 feedback run stays within `1.83e-11`. No physical QPU job, noisy-hardware
result, or quantum advantage is claimed. The corresponding records are in
`increment_results/two_phase_qiskit_hybrid/qiskit-two-phase-hybrid-20261202T080232Z/`
and `qiskit-two-phase-hybrid-20261202T075748Z/`.

## Primary model source

The variable-density phase-diffusion mass flux and momentum correction follow
the conservative Navier--Stokes/Cahn--Hilliard formulation discussed by Zhang,
Guo, and Li, *A fractional step lattice Boltzmann model for two phase flows
with large density differences*,
[arXiv:1812.02459](https://arxiv.org/abs/1812.02459). This code does not claim
to reproduce their MRT-LBM, fractional-step profile correction, selective
filter, or published high-density-ratio validation.
