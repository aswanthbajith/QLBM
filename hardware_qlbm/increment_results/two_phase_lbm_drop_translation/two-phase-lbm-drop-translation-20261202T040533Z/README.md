# Coupled D2Q9 translating-drop check

Two pressure-balanced circular drops, at equal density and at a resolved density ratio near 800, are initialized with spatially uniform velocity and then evolved without resetting the flow. The report compares their periodic centers and final phase fields against analytic uniformly translated tanh profiles, and records mass, momentum, Mach, and velocity uniformity, including a relative total-momentum gate. This is a uniform-translation benchmark at one grid spacing; it does not validate capillary-driven flow, wall behavior, or physical QPU execution.

The equal-density case passes all gates. The resolved density-ratio-800 case
passes phase translation, profile, and mass checks but fails the declared
relative global-momentum tolerance (`1.253e-6` measured versus `1e-8`).
