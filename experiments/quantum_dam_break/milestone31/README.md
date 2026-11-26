# Milestone 31 — Derived quantum material arithmetic

Objective: preserve the M30 parameter-calibrated D3Q19/D3Q7 finite-width dam break, while replacing local kinematic viscosity, physical gauge pressure and shear relaxation rate calculations with reversible circuits. M30 is a numerical candidate, not an experimentally validated water–air solver. No physical equations, geometry, viscosity, surface tension, gravity, or timestep changed.

## Circuit

`JointDerived` composes M28 moments/materials with three new derived outputs using one X/CX/CCX gate schedule. No host readout between those stages. For S=2^k and quantized input ticks P,R,M, the outputs are:

- pressure ticks `floor((P*R+S/2)/S)` at scale 3S, since cs²=1/3;
- viscosity ticks `floor((M*S+floor(R/2))/R)` at scale S;
- relaxation ticks `2*S-floor((12*M*S+floor((R+6*M)/2))/(R+6*M))` at scale S, using `s=2*rho/(rho+6*mu)` (equivalent to `1/(0.5+nu/cs²)` before rounding).

CDKM modular add/subtract, signed controlled shift-and-add, positive restoring division, copy/uncompute. Domain restricted to the M30 small-viscosity positive material range; invalid inputs are rejected by classical guards, not a coherent validity flag. Signed pressure product rounded ties toward +infinity, positive division nearest ties upward; rate ties downward. No table of precomputed answers. Pressure is a diagnostic in the default face-force formulation; nu and rate feed dynamics. Fixed-point output decoding is classical scale conversion. Existing state preparation, MRT transforms, force calculation, nonlinear equilibrium and limiter remain classical; all circuit simulations execute on a classical CPU. No quantum advantage or hardware execution claimed.

## Reproduce

From `experiments/quantum_dam_break` with the existing dependencies:

```sh
bash milestone31/reproduce.sh --full-regression
```

The full replay uses the original M30 initialization and 1280 timesteps, compares against the saved M30 gate and classical reference trajectories at identical parameters, times and scales. `acceptance.json` contains numerical thresholds and the actual measured comparison. Physical acceptance remains false; the prior sharp-interface stress, droplet Laplace pressure, resolution, consistent material momentum and experimental checks remain unresolved. The 40-bit representation was selected after a precision sweep (24 and 32 bit fail the selected viscosity tolerance; 48 bit tested locally, not used for the trajectory). `audit.json` gives absolute errors against the continuous formula, exact integer checks and resources. The frozen reference cache uses the same circuit as the evolving state. A sparse two-branch complex superposition and inverse test verifies the basis permutation, not a dense 1909-qubit statevector.

`render.py` reconstructs nu/rate via the actual gate oracle from saved quantized density and viscosity fields at all 21 times, and augments VTK arrays; these are reproducible diagnostic recomputations. Pressure values are cell-centred gauge pressures, not validated wall impact loads. Native Qiskit optional export test skipped (dependency absent). See `SOURCE_AUDIT.md` for scientific algorithm choices and limitations.
