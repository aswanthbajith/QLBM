# Hardware-oriented two-phase QLBM — independent research prototype

This standalone prototype does not modify or depend on the original QLBM or prior approaches. It is not a finished production two-phase solver. Most bundled numeric data are from local NumPy quantum gate/density-matrix and classical-fluid simulations; no QPU job has been submitted. An optional isolated environment has Qiskit 2.6.2 and compiles one known-state signed two-distribution streaming case to a generic basis. No backend target, hardware routing, noisy simulation, or physical execution has been used.

## Run locally

Python 3.10+:

```sh
pip install -r requirements.txt
python experiment.py
python visualize.py
```

The local simulator applies X, controlled X, Ry and controlled Ry to amplitudes, or applies gates and the exact reset channel to density matrices. No measurement feedback for the 1D experiments. The 2D hybrid experiment reconstructs exact amplitudes each step and uses classical collision/recoloring followed by new quantum preparation. `results/validation.json` records actual assertions and resource counts; all comparisons are to independent index-based streaming / stochastic collision. No external CFD benchmark is included. `results/dam_break_proxy_fields.npz` includes all 13 snapshots (0 through 12), with populations indexed `[time,y,x,vy,vx,phase]`, fields indexed `[time,field,y,x]`, and fields named in `names`. GIF is rendered from those snapshots without interpolation.

## Encoding and 1D experiments

Little endian: q0 phase (0 liquid, 1 gas), q1 and q2 direction, q3 and q4 position. Direction integers 0 rest, 1 left, 2 right, 3 unused. The five-qubit basis index is `8*x+2*v+p`. Equal phase probability encoding is `sqrt(f[x,v,p]/(2*M[p]))` for each phase of positive known mass M[p]. The measured probability must be multiplied by `2*M[p]`, not by total mass. This is valid for phase-conserving streaming/diffusion; sources or phase change would require new handling. The 1000:1.2 contrast test verifies encoding and decoding only, not a physical density-ratio flow. No physical water/air parameters enter the 1D dynamics. The low-cost initial state is prepared with 2 Ry(pi/2), 1 X, 3 CX. Streaming uses two CX and two CCX per step with periodic boundaries. All 32 basis states were verified, including identity on invalid direction. Global momentum is conserved by the periodic streaming permutation.

The diffusion experiment uses reset on both direction qubits (a nonunitary physical channel), followed by controlled Ry coin preparation. Liquid probabilities (rest,left,right) are (2/3,1/6,1/6); gas (1/3,1/3,1/3). This implements a full-relaxation linear advection-diffusion kinetic collision to zero drift. It preserves each phase's mass but not momentum, and does not model pressure, immiscibility or coupled Navier–Stokes collision. For long wavelengths on an unbounded lattice, D=1/6 and 1/3 in lattice units respectively. Reset traces out old direction information; no user-side intermediate measurements or classical updates are needed. Exact local density-matrix probabilities agree with a classical Markov reference for six steps. Device reset fidelity and native circuit cost are unknown.

## 2D dam-release proxy: deliberately hybrid

4×4 D2Q9, nine circuit qubits, encoding q0 phase, q1:2 vx, q3:4 vy, q5:6 x, q7:8 y; 288 valid basis states of 512. Reflection is specular per wall/axis (not no-slip bounce-back). Streaming has 14 CX, 2 CCX and 2 triple-controlled X per step. Initial column spans x=0,1 and y=0,1,2. Initial partial densities 1.1 (liquid) and 1.0 (gas), lattice units, zero velocity. D2Q9 product weights; common isothermal equilibrium with sound speed squared 1/3. BGK full relaxation (tau=1), body-force velocity shift `uy <- uy - 0.012 * liquid_mass_fraction`, recoloring beta=0.55 using normalized central color gradient and zero-velocity weights. No calibrated capillary stress term, hydrostatic initialization, independently validated physical dam-break benchmark, or realistic density ratio. The liquid field is mass fraction, not volume fraction. Isothermal pressure is rho/3. This is a reduced gravity-driven, segregating binary-mixture dam-release proxy, not a validated water-air dam break. Local collision checks phase masses and momentum including applied impulse; walls exchange momentum. Classical reconstruction and re-preparation per step are essential in this implementation.

Generic state preparation uses a binary tree of multi-controlled Ry gates (233–287 logical rotations per step, up to 8 controls); synthesis and routing can make it prohibitively costly. The nine-qubit register is not proof of hardware feasibility. The 2D circuit is provided for one-step transpilation/experimental feasibility testing only; full 12-step QPU loop is not implemented. No quantum advantage claim.

## Local full-link streaming optimization

The 1 December 2026 local addition factors the full-link wall permutation into 42 logical gates with four clean work qubits. It matches all 512 system basis states, preserves invalid codes, and returns the work qubits to zero on complex superpositions. The recovered transposition circuit uses 378 logical gates and no work qubits. Both use multi-controlled logical X operations; native gate counts and routing costs have not been measured because Qiskit and a backend are unavailable. D1Q3 periodic streaming remains the four-gate, four-layer circuit.

The exact comparison, 17-qubit one-step resource accounting, and limitations are in [`STREAMING_OPTIMIZATION.md`](STREAMING_OPTIMIZATION.md). New 12-step fields and visualizations are saved under `increment_results/stream_optimized/`; the recovered ZIP outputs at their original paths are preserved. Qiskit generic-basis compilation now exists for a separate signed two-distribution 4x4 streaming case; the recovered wall-streaming circuit still has no target-aware routing or native-device estimate.

Run `python3 collision_increment.py` for the 128-case D1Q3 reference study; its current outputs go to `increment_results/collision_verified/`. Run `python3 dam_increment.py` and the export command in `STREAMING_OPTIMIZATION.md` for the 12-step factored full-link run. The milestone status and probability-versus-physical-mass accounting are summarized in [`RESEARCH_STATUS.md`](RESEARCH_STATUS.md).

The D1Q3 two-phase BGK assumptions, local mass and mixture-momentum derivation, channel dilation, and physical limits are detailed in [`D1Q3_COLLISION_MODEL.md`](D1Q3_COLLISION_MODEL.md). The adaptive target is classically computed before its stochastic map is dilated into a quantum channel.

[`RESOURCE_ACCOUNTING.md`](RESOURCE_ACCOUNTING.md) records compact state-register widths against an explicit two-bit-per-population 48-bit baseline, the 4/8-cell D1Q3 and 4×4/8×8 D2Q9 cases, larger theoretical widths, and whole-step costs where local circuits exist. It labels unknown large-grid circuit costs as unimplemented and does not infer advantage from register size.

## Five-qubit D1Q3 transport preparation

Run `python3 qpu_transport.py` to prepare a local, measurement-ready five-qubit circuit suite for three mixed-phase population profiles at zero, one, two, and three periodic-streaming steps. The profiles cover equal phase mass, a 10:1 ratio, and a 1000:1.2 high-contrast encoding case. The exporter writes logical circuits, NPZ/CSV data, and an exact-reference report to `increment_results/qpu_transport/`. It does not submit a job. The phase-balanced encoding uses known external phase-mass scales; it does not infer or enforce physical mass conservation.

The optional IBM path is documented in [`QPU_TRANSPORT.md`](QPU_TRANSPORT.md). `--backend BACKEND` only checks and transpiles for that explicitly selected backend. A physical submission additionally requires `--submit`. The current environment lacks Qiskit and Qiskit Runtime, so no backend is available locally and this adapter has not been SDK-tested.

## Actual IBM hardware execution

Install optional dependencies in a supported local environment:

```sh
pip install qiskit qiskit-ibm-runtime
```

Configure your IBM account using IBM Quantum's official instructions; never paste credentials into chat or commit them. Find an available physical backend in your IBM Quantum dashboard. With its actual name replacing BACKEND:

```sh
# Transpile only, no QPU allocation
python qpu.py --backend BACKEND --suite transport
# Explicitly submit once satisfied with resources
python qpu.py --backend BACKEND --suite transport --submit --shots 8192
# Read the submission.json path printed by the runner, retrieve when job completes
python qpu.py --retrieve qpu_runs/TRANSPORT_RUN/submission.json
# After transport succeeds, inspect/submit diffusion (requires reset support)
python qpu.py --backend BACKEND --suite diffusion
# High-depth 2D one-step experiment: transpile first, not recommended to submit blindly
python qpu.py --backend BACKEND --suite dam-step
```


## New NSCH two-phase solver milestone

[`TWO_PHASE_SOLVER_SPEC.md`](TWO_PHASE_SOLVER_SPEC.md) documents a new
periodic incompressible Navier--Stokes/Cahn--Hilliard model and a complete
variable-density continuum timestep in `two_phase_solver.py`, plus a
two-distribution D2Q9 kinetic timestep in `two_phase_lbm.py`. The continuum
step includes conserved interface transport, phase-dependent density and
viscosity, diffusion-induced mixture mass flux, capillary forcing, and a
variable-density pressure projection. The kinetic step evolves a pressure
distribution and a Cahn--Hilliard distribution with BGK collision, variable
density/viscosity corrections, and periodic streaming. Its four density-ratio
checks cover only one 4×4 step on a smooth weak-composition field; they do not
establish high-contrast stability. Separate direct-DFT and scalar-loop
references cross-check the two implementations on the existing 4×4 gate.
The continuum model additionally passes a static planar-interface check and a
radius-12 drop pressure-balance check on 64², 128², and 256² grids; see
`increment_results/two_phase_interface/`. The separate D2Q9 population LBM
now passes a bounded 200-step 64² planar slab and one equal-density static
drop when initialized with capillary-balanced pressure; pressure differs from
the measured discrete `sigma/R` by 2.81%. A zero-pressure saturated-drop run
still exceeded 1 after 12 steps. Kinetic interface grid convergence is still
open. Separate static-drop cases
remain bounded through a resolved density ratio of about 800, but physical
Laplace-pressure errors reach 9.1% at 100:1 and 13.7% at nominal 833:1; see
`increment_results/two_phase_lbm_density_ratio/` and reproduce them with
`python3 two_phase_lbm_density_ratio_validation.py`. Separately, a uniform-phase
shear wave converges to the analytical Navier--Stokes viscosity limit with
orders 2.008 and 1.998 on 16², 32², and 64² grids; see
`increment_results/two_phase_lbm_hydrodynamic/` and reproduce it with
`python3 two_phase_lbm_hydrodynamic_validation.py`.
Prescribed-velocity planar-interface transport also moves both interfaces
0.993 lattice units against a 1.0-unit analytic shift; see
`increment_results/two_phase_lbm_advection/` and
`python3 two_phase_lbm_advection_validation.py`. This checks phase advection,
not capillary-driven interface dynamics.
The kinetic pressure jump also follows the discrete Laplace trend across five
drop radii on a fixed 64² grid (R²=0.99994); see
`increment_results/two_phase_lbm_laplace/`. This radius sweep is not grid
refinement or high-density-ratio validation.

This is the first classical kinetic milestone for new QLBM development. An
ideal logical hybrid step now separates classical collision, direct ideal
statevector loading, logical streaming, and exact decode; it matches the
classical kinetic step and scalar reference on the 4×4 case. Qiskit 2.6.2 has
also compiled preparation plus logical streaming for one known post-collision
state: the factorized circuit uses 1,084 generic CX gates, with 76 CX beyond
separate preparation. A ten-step finite-shot Statevector experiment also feeds
8,192-shot counts back into each next classical timestep; it restores global
phase mass and flow moments, while maximum order-parameter error reaches 0.055
against the deterministic run. This remains ideal simulator sampling of one
4×4 case. The shear-wave result validates bulk viscosity only; it does not
validate interface dynamics. A separate 200-step 64² capillary relaxation
with a circular control now passes for the kinetic solver at a measured
effective density ratio of 160.6:1. The material pair is nominally 833.3:1,
but this bounded run uses phase amplitude 0.99; the near-pure effective-800:1
case still fails after 16 steps. This is one grid and has no independent
transient oracle or convergence study. Reproduce the response and parameter
probes with `python3 two_phase_lbm_high_density_capillary_validation.py`.
An experimental `mass_conservative_flux` phase-bounds policy was also tested
at effective density ratio about 800:1. Its ellipse completed 200 steps, but
the matched pressure-balanced circle reached Mach 0.883 on attempted step 11.
It is a global classical projection/FFT stabilization, not a validated local
interface flux. See `two_phase_lbm_flux_bounds_validation.py` and its saved
failure/control report before using the option.
Wall/wetting, high-contrast dynamic accuracy and convergence, full dynamic
interface validation, noisy-device simulation, and physical QPU results remain
open. The previous D1Q3 and reduced D2Q9 quantum artifacts remain separate
experiments.

The 64x64 effective-160.6:1 ellipse and pressure-balanced circle also complete
200 steps in both `classical` and `logical_exact` modes. Maximum final phase
population differences are `8.0e-15` and `8.8e-15`; the exact-logical run
reports 18 qubits, a 4 MiB statevector lower bound, and 24 logical streaming
operations per step. Collision, force evaluation, and known-state preparation
remain classical. This is exact NumPy logical streaming, not finite-shot or
physical QPU execution. Reproduce it with
`python3 two_phase_lbm_hybrid_capillary_validation.py`; the report and fields
are under `increment_results/two_phase_lbm_hybrid_capillary/`.

`two_phase_solver_runner.py` exposes reusable full-timestep loops in
`classical`, `logical_exact`, and optional ideal `qiskit_sampled` modes, plus a
separate scalar-reference runner and population/macroscopic comparison. Its
per-run report records parameters, diagnostics, logical state size, shots and
measurement bits, classical correction-step counts and projection/FFT work,
and states explicitly that no physical QPU job, device target, or noise model
was used. Usage and the execution boundary are in
[`TWO_PHASE_SOLVER_SPEC.md`](TWO_PHASE_SOLVER_SPEC.md). Focused orchestration
checks run with `python3 -m unittest test_two_phase_solver_runner.py -v` from
this directory. Passing these checks verifies implementation agreement for
the discrete update, not high-density dynamic-flow accuracy.

## Signed two-distribution logical periodic streaming

`two_phase_quantum_streaming.py` maps signed flow and phase populations on
rectangular power-of-two periodic grids. Magnitudes use a common L1-normalized
probability, with separate sign and distribution bits. The factorized
direction code uses `2*(log2(Nx)+log2(Ny))` logical controlled-X operations
and no work ancillas: eight operations / at most three controls on 4×4, and
twelve operations / at most four controls on 8×8. The independent coordinate
map checks all 1,024 4×4 and 4,096 8×8 basis labels, inverse streaming,
full-grid periodic return, and complex superpositions. A direct
direction-index baseline uses 24 operations on 4×4 and 36 on 8×8. These are
logical counts, not device costs. Run
`python3 -m unittest test_two_phase_quantum_streaming.py -v` and
`python3 two_phase_quantum_streaming_validation.py` to reproduce the checks and
an ideal seeded 8,192-shot sample. `logical_hybrid_step_exact` additionally
compares a complete classical-collision/logical-streaming/exact-decode step to
the vectorized kinetic solver and independent scalar reference, including an
8×8 one-step cross-check. This is a NumPy logical-gate simulation. A separate
Qiskit script compiles one known 4×4 post-collision state and checks its
generic-basis measurement probabilities:

```sh
/home/aswa/.venvs/qlbm-quantum-20261201/bin/python two_phase_qiskit_streaming_compile.py
```

Its 6,034-gate / 1,084-CX result omits target topology, routing, noise, and
finite-shot feedback. Generic costs are not hardware costs; state preparation
is specific to this classically known field. Reproduce the ideal simulator
feedback loop with:

```sh
/home/aswa/.venvs/qlbm-quantum-20261201/bin/python two_phase_qiskit_hybrid_validation.py --shots 8192 --steps 10
```

The 4×4 ten-step ideal Statevector feedback run with 8,192 shots is recorded in
`increment_results/two_phase_qiskit_hybrid/qiskit-two-phase-hybrid-20261202T080232Z/`.
An 8×8 one-step ideal Statevector run with 8,192 shots is recorded in
`increment_results/two_phase_qiskit_hybrid/qiskit-two-phase-hybrid-20261202T075748Z/`.
Its maximum order-parameter sample error was `0.0623`; the measured population
moments are reconciled classically, while the reported physical-momentum
residual remains nonzero. Its 12-qubit Qiskit Statevector probability output
matches the logical NumPy stream within `6.51e-10` against a `2e-8` comparison
tolerance. This is not a physical measurement, noisy run, or complete hardware
result.

## 8×8 synthetic topology compile

`two_phase_qiskit_scaled_topology_validation.py` routes the 12-qubit signed
streaming permutation plus a 12-RY product-state verification probe over
synthetic 12-node line, ring, and 3×4-grid graphs. All nine layouts preserve
the NumPy logical-stream probabilities within `1.67e-16`; the grid SABRE route
uses 244 CX gates at depth 453. The compiled circuit does not contain
population loading, collision, noise, or device-specific calibration. Full
setup, results, and resource boundaries are in
[`TWO_PHASE_QISKIT_SCALED_TOPOLOGY_STUDY.md`](TWO_PHASE_QISKIT_SCALED_TOPOLOGY_STUDY.md).

## References

- IBM Quantum Sampler quickstart: https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/get-started-with-sampler
- IBM Quantum target / transpiler: https://quantum.cloud.ibm.com/docs/en/qiskit/represent-quantum-computers
- IBM dynamic circuits: https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/execute-dynamic-circuits
- Latva-Kokko, M. and Rothman, D.H. (2005), Diffusion properties of gradient-based lattice Boltzmann models of immiscible fluids, Physical Review E 71, 056702. https://doi.org/10.1103/PhysRevE.71.056702 (inspiration for recoloring, not reproduction of complete published model).
