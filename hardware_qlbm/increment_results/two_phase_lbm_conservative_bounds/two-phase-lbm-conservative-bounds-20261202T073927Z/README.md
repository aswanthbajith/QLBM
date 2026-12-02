# Mass-conservative phase-bounds projection validation

The report checks the optional `mass_conservative_l2` policy. A 64-iteration global KKT solve constrains the streamed order parameter and preserves phase mass; D2Q9 weights reanchor the populations. This is a nonlocal classical stabilization, and strict rejection remains the default.

## Recorded high-density capillary cases

| Case | Projection calls | Aspect-ratio change | Free-energy change | Projection energy contribution | Maximum point correction |
|---|---:|---:|---:|---:|---:|
| `sigma_0p1_nu_0p1` | 84/100 | -1.968e-03 | -4.238e-05 | -1.388e-05 | 1.755e-04 |
| `sigma_0p03_nu_0p1` | 76/100 | -5.899e-04 | -3.063e-06 | -3.583e-07 | 4.328e-05 |
| `sigma_0p1_nu_0p3` | 65/100 | -1.652e-03 | -3.052e-05 | -2.439e-06 | 9.979e-05 |
| `sigma_0p03_nu_0p3` | 24/100 | -4.963e-04 | -2.583e-06 | -2.675e-08 | 1.865e-05 |

The equal-area circle changed aspect ratio by 2.220e-16 and used the projection 84 times. The independent ten-step 4x4 scalar-loop comparison has maximum phase-population error 4.663e-15 and flow-population error 1.821e-19. It checks implementation consistency only; it is not an oracle for the 64x64 trajectories.

A 20-step 64x64 segment of the first ellipse case also matches the explicit Python-loop implementation within 3.886e-15 for phase populations and 4.039e-17 for flow populations; the scalar path activated projection 4 times. This checks two implementations of the same discrete model, not hydrodynamic accuracy.

The 64x64 capillary response remains exploratory and has no independent continuum transient or convergence study. No simulator, QPU, or physical measurement was used. See `validation.json` for limitations and `conservative_phase_bounds_capillary_fields.npz` for fields and per-step traces.
