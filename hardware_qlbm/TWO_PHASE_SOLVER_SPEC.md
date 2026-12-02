# New two-phase solver: model, timestep, and validation boundary

## Scope

`two_phase_solver.py` is the first complete, executable timestep for a new
one-fluid, diffuse-interface model. It is a classical NumPy reference backend
for developing the hardware-oriented solver. It does not modify or reproduce
the parent QLBM implementations, and it is not yet a quantum-circuit timestep.
The model currently uses periodic boundaries, an explicit first-order time
update, and periodic Fourier derivatives. There is no wall wetting/contact-angle
model, gravity benchmark, or physical QPU execution in this milestone.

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
   `-div((1/rho^(n+1))*grad(p^(n+1))) = -div(u*)/dt` by conjugate gradients.
   Subtract the mean pressure to fix the periodic gauge.
6. Project `u^(n+1)=u*-(dt/rho^(n+1))*grad(p^(n+1))`, retain the zero-mean
   pressure as a diagnostic field, and report phase/mass balance, pressure
   residual, and maximum divergence.

Spatial derivatives use Fourier wave numbers on a periodic rectangle. The
even-grid Nyquist derivative is set to zero so real fields retain conjugate
symmetry. The update is explicit and first order in time; the code does not
apply nonlinear spectral dealiasing and does not claim unconditional stability
or free-energy monotonicity. The caller must choose `dt` and resolution from
stability, accuracy, and convergence studies.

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
p   = cs^2 * sum_i g_i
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
in Zhang, Guo, and Li (2019), specialized here to single-relaxation-time and
periodic boundaries. The code includes their density-gradient, capillary,
viscous, and diffusive-momentum force corrections. The published method uses
MRT relaxation and also adds phase-profile/flux corrections and filtering for
large density ratios. Those features and their published benchmark validation
are **not** claimed as implemented here; SRT stability with density contrast
has not been established.

`two_phase_lbm_reference.py` performs collision and pull-streaming with scalar
loops and an independent D2Q9 stencil. Tests compare all 18 post-step
populations on the 4x4 grid for density ratios 1, 10, 100, and 833.33. The
reproducible sweep uses a smooth weak-composition field and one step per ratio;
it checks implementation consistency and mass accounting only. The reference is
intentionally limited to 16 cells. This is not evidence that the 4x4 grid
resolves an interface, that BGK is stable for developed high-contrast flow, or
that the continuum NSCH and LBM paths converge to one another.

## Current validation

The focused tests run only on 4x4 arrays. They check the variable-density
continuum step against the direct-DFT/dense-solve oracle and the two-distribution
LBM step against the scalar-loop collision/pull-stream reference. They also
check equilibrium/source moment identities, uniform stationarity,
phase-derived mass conservation, the continuum pressure projection, input
domains, and rejection rather than clipping. The continuum model additionally
checks that the implemented chemical potential is the finite-difference
variational derivative of its discrete free energy, that the scalar DFT oracle
gives the same energy, and that zero-velocity Cahn--Hilliard evolution follows
the predicted free-energy dissipation identity. These validate the discrete
thermodynamic equations on smooth small-grid fields; they do not validate a
resolved interface. Run them from
`hardware_qlbm` with
`python3 -m unittest test_two_phase_solver.py test_two_phase_lbm.py test_two_phase_model.py -v`.
Run the signed logical streaming checks separately with
`python3 -m unittest test_two_phase_quantum_streaming.py -v`, and regenerate its
ideal signed-population sample with
`python3 two_phase_quantum_streaming_validation.py`.
The scripts `two_phase_solver_validation.py` and
`two_phase_lbm_validation.py` write compared fields and reports to new
timestamped directories under their respective `increment_results/` folders.
The continuum report also checks the total periodic momentum budget against
the integrated body-force impulse, in addition to the capillary stress's zero
net internal force.
These checks establish implementation agreement for the declared discrete
steps only.

They do **not** establish resolved interface width, stationary planar-interface
behavior, spurious-current level, Laplace pressure, contact-angle behavior,
high-density-ratio stability, dam-break agreement, grid convergence, or
physical QPU behavior. Per the existing 4x4 research gate, this implementation
must not be benchmarked on a larger fluid grid until the small-domain acceptance
criteria are met or the user changes that constraint.

## Quantum and hybrid boundary

The new D2Q9 kinetic equations and classical collision/streaming step exist.
There is an ideal logical hybrid timestep, but not an executable Qiskit circuit
or measurement-driven hybrid run.
The current D1Q3 collision and reduced D2Q9 streaming experiments remain
separate and are not silently reused as a full NSCH circuit. In particular,
both new population distributions can be signed, unlike the existing
nonnegative-probability encoding. The variable-density continuum reference
contains a classical pressure projection; the kinetic LBM instead evolves its
pressure distribution and force corrections without that separate Poisson
solve.

A separate logical periodic-streaming map now targets the signed flow/phase
populations on 4x4. It uses L1-normalized probabilities for population
magnitudes, a sign bit, a distribution selector, four direction bits, and four
cell-address bits. Independent x/y direction codes give an eight-operation
multi-controlled-X logical list with at most three controls. A conventional
direction-index encoding needs 24 such operations and up to five controls for
the same 4x4 shifts; both maps pass the same exhaustive checks. This is a
logical gate-count comparison only, not a native-cost comparison. An
independent coordinate reference checks all 1024 basis labels, inverse
streaming, four periodic steps, complex superpositions, and exact
signed-population decoding.
The 448 unused direction labels receive a reversible extension but are not
populated by the encoder. These logical gates have not been decomposed into
Qiskit or synthesized against device connectivity.

`logical_hybrid_step_exact` connects the LBM stages: classical BGK collision
and force evaluation, direct NumPy amplitude loading, logical periodic
streaming, and exact probability/sign/L1 decoding. On the saved 4x4 case its
phase output agrees with the vectorized classical step within `2.78e-17` and
the independent scalar reference within `8.33e-17`. State preparation is not
compiled, exact probabilities stand in for measurement, and finite-shot counts
are not fed back into a following timestep.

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
sign-labeled basis states, with unused direction codes). State preparation,
collision gates, measurement/readout overhead, routing, readout error, and
classical wall-clock costs have not been measured. Reconstructing every small
population from finite shots is governed by its probability under the common
L1 normalization `sum(|g_i|+|h_i|)`; low-probability values can dominate
sampling cost. The 8192-shot example in
`increment_results/two_phase_quantum_streaming/` is one ideal multinomial
sample, not a noise or hardware result. In the 4x4 logical comparison, the
factorized direction code reduces the controlled-X operation count from 24 to
8 and maximum control count from five to three. The existing 9-qubit
single-distribution D2Q9 streaming result is not the circuit for this
two-distribution signed state. No QPU job, measurement-driven timestep, or
quantum advantage is claimed.

## Primary model source

The variable-density phase-diffusion mass flux and momentum correction follow
the conservative Navier--Stokes/Cahn--Hilliard formulation discussed by Zhang,
Guo, and Li, *A fractional step lattice Boltzmann model for two phase flows
with large density differences*,
[arXiv:1812.02459](https://arxiv.org/abs/1812.02459). This code does not claim
to reproduce their MRT-LBM, fractional-step profile correction, selective
filter, or published high-density-ratio validation.
