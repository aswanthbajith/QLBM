# High-density continuum interface validation

`density_contrast_interface_fields.npz` preserves the initial and one-step phase, velocity, pressure, and radial-coordinate fields at dx=1, 0.5, and 0.25. `validation.json` compares the pressure jump for a static density-ratio 1000:1.2 drop against an independent radial diffuse-Korteweg integral and records mass, speed, divergence, and pressure-solver residual gates. This validates one static case in the classical continuum backend only. It is not dynamic-flow, kinetic-LBM, dam-break, or QPU validation.
