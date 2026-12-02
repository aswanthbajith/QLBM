# 4x4 NSCH timestep cross-check

`step_4x4.npz` preserves the input and outputs from the vectorized NumPy step and the independent direct-DFT/dense-solve oracle. `validation.json` records model parameters, numerical differences, solver residuals, and scope limits. This is implementation verification only; it is not a resolved two-phase interface benchmark or QPU result.
