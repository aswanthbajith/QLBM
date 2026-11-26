# Milestone 29: Full-trajectory regression of the converted macro arithmetic

## Goal and scope
Do not add any new quantum physics operators until M28 is validated from the original M27 initial state. The previous M28 animation showed only steps 1280–1296, not the collapse. Its per-field colour scales were separately recomputed, so direct visual comparison was invalid. The full replay uses the identical M27 8192-cell initial state, material parameters, geometry, forces, collision, limiter, and transport. Only the already-converted 40-fractional-bit moment/material circuit and a consistent reference cache are used. The fixed-point circuit is exactly the M28 CDKM circuit; no classical formula replaces its gate simulation.

## Corrected integration
- M28's hydrostatic reference collision was computed with classical arithmetic; the gate backend now caches the result of its own arithmetic and dissipation subroutines on the same stationary reference (zero surface tension). The frozen population state is exactly preserved in the tested configuration, while its decoded velocity remains at the scale of fixed-point rounding. This does not prove a general hydrostatic equilibrium for moving interfaces.
- The `reference` collision backend now bypasses the quantum macro arithmetic, making the solver reference mode independently classical at the collision stage. For full regression the archived M27 **gate** trajectory is the comparator, isolating the macro arithmetic conversion. Both use the same physical equations.
- Independent nearest rounding of signed populations can give a phase sum outside [0,1] by a few ticks, even when the unquantized sum is admissible. No clipping is used. The input quantization error bound for the seven phase populations is 3.5/2^k. The complete run uses the existing 1e-10 phase tolerance; raw and decoded phase mass are both reported. 48-bit arithmetic is an endpoint precision study, not the integrated replay precision.
- All matched animations use identical timestamps and shared colour limits. Visual comparison is for identical computed quantities, not a generated illustration. The 3D surface is reconstructed from the actual liquid fraction at 0.5.

## Run
From `experiments/quantum_dam_break`, using the established Python environment:
```
bash milestone29/reproduce.sh
```
The exact archived M27 gate outputs under `milestone27/results/gate` are required as the immutable regression reference. `audit.py` verifies integer arithmetic and precision on 16384 input cells per precision, plus the hydrostatic cache. `run.py` performs the full 1280-step replay, captures 21 3D fields and per-step motion and wall-adjacent pressure diagnostics. `acceptance.py` checks explicit numerical thresholds and fails if any are unmet. `render.py` makes synchronized comparisons. Run `python -m pytest -q milestone29/tests milestone28/tests milestone27/tests` for focused regression. The optional full regression invocation is documented in `reproduce.sh`.

## Limits
Numerical agreement with M27 is not experimental validation. Both solvers still use excessive viscosity (nominal Re 212 versus about 98847 for a representative 10 cm water column), an experimental pressure/force formulation, and a diffuse interface. The wall-adjacent gauge pressure is not a validated wall impact load. State preparation and exact simulator readout are classical; the converted parts use X/CX/CCX gate simulation, not physical quantum hardware. No new quantum operator or claim of speedup. No new external literature is needed for this regression; M28's source audit records the CDKM arithmetic references. Local changes only; no remote push.
