# Mass-conservative phase-bounds projection validation

The report checks the optional `mass_conservative_l2` policy. A 64-iteration
global KKT solve constrains the streamed order parameter and preserves phase
mass; D2Q9 weights reanchor the populations. This is a nonlocal classical
stabilization, and strict rejection remains the default.

## Recorded high-density capillary cases

| Case | Projection calls | Aspect-ratio change | Free-energy change | Projection energy contribution | Maximum point correction |
|---|---:|---:|---:|---:|---:|
| `sigma_0p1_nu_0p1` | 84/100 | -1.968e-3 | -4.238e-5 | -1.388e-5 | 1.755e-4 |
| `sigma_0p03_nu_0p1` | 76/100 | -5.899e-4 | -3.063e-6 | -3.583e-7 | 4.328e-5 |
| `sigma_0p1_nu_0p3` | 65/100 | -1.652e-3 | -3.052e-5 | -2.439e-6 | 9.979e-5 |
| `sigma_0p03_nu_0p3` | 24/100 | -4.963e-4 | -2.583e-6 | -2.675e-8 | 1.865e-5 |

The equal-area circle changed aspect ratio by `2.220e-16` and used the
projection 84 times. The independent ten-step 4x4 scalar-loop comparison has
maximum phase-population error `4.663e-15` and flow-population error
`1.821e-19`. It checks implementation consistency only; it is not an oracle
for the 64x64 trajectories.

The 64x64 results are exploratory and have no independent hydrodynamic
trajectory reference or convergence study. No simulator, QPU, or physical
measurement was used. See `validation.json` for limitations and
`conservative_phase_bounds_capillary_fields.npz` for fields and per-step traces.
