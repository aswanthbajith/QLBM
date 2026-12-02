# Coupled D2Q9 translating-drop check

Pressure-balanced circular drops, at equal density and at a resolved density ratio near 800, are initialized with spatially uniform velocity and then evolved without resetting the flow. The report compares their periodic centers and final phase fields against analytic uniformly translated tanh profiles, and records mass, momentum, Mach, and velocity uniformity, including a relative total-momentum gate. This is a uniform-translation benchmark at one grid spacing. High-density cases sweep speed from 0.01 to 0.1 and phase mobility from 1e-5 to 1e-3 while keeping tau_phase fixed; it does not validate capillary-driven flow, wall behavior, or physical QPU execution.

Raw flow populations are included so the unweighted population first moment
can be separated from physical `sum(rho*u)`. At resolved density ratio 800 and
speed `0.05`, the former changes by `-0.01168`, while the latter changes by
`+0.02968`; the population first moment is not physical momentum.
