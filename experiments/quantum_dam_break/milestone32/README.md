# Milestone 32 — Reversible force arithmetic

Objective: convert the easiest remaining arithmetic inside the actual calibrated M31 three-dimensional dam-break evolution, not change the numerical model. Uses M31 40-bit macro/material oracle and two 48-bit force circuits; all computational-basis arithmetic is X, CX, CCX. The existing quantum-channel relaxation and transport remain in use. No physical hardware runs.

## Arithmetic and data flow

Let `S=2**k`, integer `J` encode the raw velocity moment, `A` encode the already classically computed pressure + capillary acceleration, `G=round(g*S)` and `V` encode the classical viscous correction. Predictor returns `A'=A-(0,0,G)` and `2J+A'`. The host evaluates viscous derivatives using the decoded predictor. Corrector returns `B=A'+V`, `2J+B`, and all 19 source words `L_i=12*(w_i/cs^2)*(c_i·B)`. For D3Q19, the integer coefficient is 0 (rest has zero dot product), 2 for cardinal directions and 1 for diagonals (rest coefficient itself is 12). Velocities are decoded with `2*S`, acceleration with `S`, sources with `12*S`. Exact source moment identities: sum L_i=0; sum c_i L_i=12B. Negative odd acceleration ticks do not lose a half-bit. Clean output registers and unchanged inputs; work registers returned to zero. The inverse is the reversed gate list.

The host quantizes the non-gravity acceleration and viscous correction at the circuit boundaries. No coherent grid-wide force operator is claimed: the pressure, chemical-potential, spatial gradients, viscous tensor, nonlinear equilibrium and MRT transforms are still classical, and data is read out between circuits. The source and corrected velocity feed actual collision and phase evolution. No additional quantum conversion of the plotting-only momentum or dynamic-pressure diagnostics.

`Force` is restricted to finite signed inputs of magnitude <1 lattice unit, with output guard bits. 48 fractional bits are selected for force stages because the absolute force components can be small and cancellation is important. 40-bit macros remain unchanged. Numerical errors are measured against the original M31 gate backend and independent M30 reference. Stationary hydrostatic cache is computed with the same force backend.

## Reproduce

From `qlbm-main/experiments/quantum_dam_break` with the historical tested environment:

```bash
bash milestone32/reproduce.sh --full-regression
```

`audit.py`: independent integer and float checks at four precisions. `state_audit.py`: local replacements evaluated on all 8,192 cells of the M31 initial and final population states. `run.py gate`: full 1280-step initial-condition replay with unchanged M30/M31 configuration. `acceptance.py`: all saved field comparisons and every recorded front, height and wetted-width history. `render.py`: computed multi-angle results and matched comparison. `tests/`: signed extremes, gravity signs, exact source moments, input preservation, workspace cleanup, sparse complex superposition/inverse, short integration and frozen hydrostatic state. Optional Qiskit export test requires Qiskit. See `results/` for actual output.

## Scientific status

This is an exact arithmetic implementation on its tested fixed-point domain, with small quantization error relative to floating physics. Gate simulation uses bit-sliced basis evaluation and sparse superposition tests; neither native hardware execution nor quantum advantage is established. Physical acceptance from M30 remains failed (sharp-interface stress, Laplace pressure, grid convergence); numerical equivalence does not establish physical reliability. The new force subcircuits run separately from the M31 macro oracle and transport. Their logical counts must not be interpreted as total simultaneous qubits for a grid-wide solver.
