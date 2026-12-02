# Experimental mass-conservative flux bounds probe

This result tests an opt-in numerical phase-bounds correction on a 64x64, nominal 833:1 material-density setup at phase amplitude 0.9999. It records a 200-step ellipse and pressure-balanced circle control. The correction first computes a global mass-constrained box target, then solves a periodic Poisson problem for face fluxes and transfers momentum with the corresponding density flux. This is a classical numerical stabilization; it is not established as a local physical interface flux. See `validation.json` for gates, exact measurements, and limitations; `fields.npz` preserves initial and final/checkpoint fields. No QPU was used.

The ellipse completed 200 steps, but the pressure-balanced circle reached Mach 0.883 on attempted step 11 and failed its control gate. The experiment does not validate near-pure capillary dynamics.
