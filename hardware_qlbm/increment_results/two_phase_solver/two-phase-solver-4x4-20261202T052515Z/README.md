# 4x4 NSCH timestep and thermodynamic checks

`step_4x4.npz` preserves the input and outputs from the vectorized NumPy step, the independent direct-DFT/dense-solve oracle, the smooth field used for free-energy checks, the nonuniform capillary-force field, and a gravity-driven step. `validation.json` records numerical differences, solver residuals, the free-energy variation and dissipation checks, the net periodic Korteweg force, and the integrated momentum budget. These checks do not resolve an interface, establish Laplace pressure, or constitute a QPU result.
