# Two-phase solver architecture and numerical contract

## Primary D3Q19/D3Q7 algorithm

The primary implementation couples a D3Q19 hydrodynamic population vector
`f[0:19]` with a D3Q7 phase population vector `h[0:7]` at every lattice site.
The array passed to `quantize` or `evolve` has shape `(26, z, y, x)`. The
macroscopic phase fraction is `alpha = sum(h)` and the pressure variable is
`p = sum(f)`. `alpha` is a lattice population sum; it is not a measured quantum
probability.

The compiled step performs the following operations:

1. Reversibly computes local moments, mixture density and viscosity from the
   D3Q19 and D3Q7 populations.
2. Evaluates the interface stencil, chemical-potential/capillary contribution
   when `sigma > 0`, gravity, pressure coupling, and the viscous correction.
3. Applies the D3Q19 multiple-relaxation-time collision and D3Q7 phase
   relaxation/source terms.
4. Applies conservative phase-flux limiting and closed-wall D3Q19/D3Q7
   streaming.
5. Uses reversible workspace cleanup and checkpoint/recomputation schedules so
   the compiled timestep can be composed over multiple steps or read out and
   reversed for selected observables.

The underlying operations are integer word circuits. `build` constructs the
connected one-step program, `evolve` repeatedly applies it in a classical
packed-register simulator, and `PopulationEvolution`/`TwoPhasePopulationStep`
wrap a small logical Qiskit representation. `storage="history"` retains every
population bank. `storage="budgeted"` uses the checkpoint schedule to trade
additional recomputation for fewer population banks.

## Fixed-point rules and units

All physical parameters and fields use lattice units. Precision `k` is one of
32, 40, or 48 fractional bits, with scale `S = 2**k` and signed integer
population ticks. Inputs are rounded by `numpy.rint` (nearest, ties to even).
The phase total at each site is rounded once; its residual is assigned to the
rest phase population so the seven integer phase populations sum to that local
rounded total. Valid inputs are finite, have 26 population fields, magnitude
below 4, and quantized phase in `[0, 1]`.

The reported `Physics.primary_validation()` preset is a reduced acceptance
configuration: density ratio 4, equal dynamic-viscosity ratio, liquid
kinematic viscosity 0.01, zero surface tension, and the preset gravity in
lattice units. It is useful for execution and selected conservation checks; it
does not validate the capillary term. `Physics()` retains the separate historic
default material values.

## Initial condition and outputs

`dam_break_populations` creates a stationary, zero-velocity pressure
distribution and a sharp 0/1 phase block. This is provided to make a small run
reproducible, not as the hydrostatic setup used by the archived full-scale
research benchmark. The CLI writes population arrays and phase fractions to a
compressed NPZ plus a JSON metadata string. The plotting helper displays a
middle-z phase-fraction slice.

## Alternative D2Q9 solver

`qlbm.multiphase.d2q9` contains a separate 2D periodic phase-field approach. It
evolves pressure and Cahn–Hilliard distributions with variable density and
viscosity, BGK collision, capillary stress and periodic streaming. The
`classical`, `logical_exact`, and `qiskit_sampled` labels describe local
classical/hybrid simulations; collision and force evaluation remain classical.
This path is not a quantum implementation of the primary D3Q19/D3Q7 solver.
Its documented stability and wetting limitations remain open.

## Verification limits

The focused regression suite in the source checkout passed for the D2Q9 unit
tests and the recorded M37, phase-flux, coherent-evolution and M38 suites. The
standalone package includes the D2Q9 tests and a small D3Q19 execution/invariant
test. The D3Q19 test checks finite outputs, rounded phase-volume conservation,
and the `[0, 1]` phase bounds on an eight-cell case; it does not compare the
whole solver against an independent classical reference.

The source checkout's broad `make check-ci` was also attempted. It stopped at
the first Ruff stage after reporting 142 lint/docstring findings in the
research source, so that target did not reach mypy, the full unit suite, or the
documentation build. Focused package tests and linting of the added CLI,
initialization, visualization, and D3Q19 regression files passed separately.

Open scientific work includes independent momentum-budget closure for the
capillary and high-density regimes, surface-tension validation, grid
convergence, larger-run stability and actual device-level execution evidence.
No QPU measurements or quantum-advantage result are part of this package.
