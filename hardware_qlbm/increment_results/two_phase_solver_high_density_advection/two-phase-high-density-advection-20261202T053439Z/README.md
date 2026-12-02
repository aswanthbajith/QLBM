# High-density continuum advection validation

`high_density_advection_fields.npz` preserves the initial and final phase, velocity, pressure, density, and analytically translated phase profile. `validation.json` records a 100-step periodic translation test at effective density ratio about 800, including translation/profile error, phase and mixture mass, physical momentum, divergence, and pressure-solve gates. This is a continuum NSCH result for one uniformly translating drop, not a kinetic LBM, capillary-driven transient, dam-break, or QPU validation.
