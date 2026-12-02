# Coupled D2Q9 translating-drop check

Pressure-balanced circular drops, at equal density and at a resolved density ratio near 800, are initialized with spatially uniform velocity and then evolved without resetting the flow. The report compares their periodic centers and final phase fields against analytic uniformly translated tanh profiles, and records mass, momentum, Mach, and velocity uniformity, including a relative total-momentum gate. This is a uniform-translation benchmark at one grid spacing. High-density cases sweep speed from 0.01 to 0.1 and phase mobility from 1e-5 to 1e-3 while keeping `tau_phase=0.8`; it does not validate capillary-driven flow, wall behavior, or physical QPU execution.

Phase translation and mass checks pass, but all high-density cases fail the
relative momentum gate: relative errors range from `1.23e-6` to `1.33e-6`,
against a tolerance of `1e-8`. The speed sweep shows the absolute residual
increasing with velocity; the 100× mobility sweep at speed `0.05` barely
changes it. The responsible hydrodynamic term remains unidentified.
