# 4x4 ten-step continuum NSCH cross-check

`continuum_ns_ch_trajectory_4x4.npz` preserves all eleven states from four density-ratio trajectories for both the vectorized solver and the independent scalar direct-DFT/dense-pressure reference. The runs include conservative phase diffusion, variable density and viscosity, gravity, capillary stress, and pressure projection. `validation.json` records per-step field errors, pressure residuals, divergence, and mass budgets. This is a smooth-field implementation cross-check on 4x4, not a resolved-interface or physical-flow benchmark.
