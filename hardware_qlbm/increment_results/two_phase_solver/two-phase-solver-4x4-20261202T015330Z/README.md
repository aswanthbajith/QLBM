# 4x4 NSCH timestep and thermodynamic checks

`step_4x4.npz` preserves the input and outputs from the vectorized NumPy step, the independent direct-DFT/dense-solve oracle, the smooth field used for free-energy checks, and a nonuniform field used for the capillary-force balance. `validation.json` records model parameters, numerical differences, solver residuals, the finite-difference variational derivative, the Cahn-Hilliard dissipation identity, and the net periodic Korteweg force. These checks do not resolve an interface, establish Laplace pressure, or constitute a QPU result.
