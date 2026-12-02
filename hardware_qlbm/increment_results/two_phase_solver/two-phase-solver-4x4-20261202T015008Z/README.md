# 4x4 NSCH timestep and thermodynamic checks

`step_4x4.npz` preserves the input and outputs from the vectorized NumPy step, the independent direct-DFT/dense-solve oracle, and the smooth field used for free-energy checks. `validation.json` records model parameters, numerical differences, solver residuals, the finite-difference variational derivative, and the Cahn-Hilliard dissipation identity. These checks do not resolve an interface, establish Laplace pressure, or constitute a QPU result.
