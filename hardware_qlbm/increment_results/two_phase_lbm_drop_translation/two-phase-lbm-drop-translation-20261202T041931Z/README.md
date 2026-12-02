# Coupled D2Q9 translating-drop check

Pressure-balanced circular drops, at equal density and at a resolved density ratio near 800, are initialized with spatially uniform velocity and then evolved without resetting the flow. The report compares their periodic centers and final phase fields against analytic uniformly translated tanh profiles, and records mass, momentum, Mach, and velocity uniformity, including a relative total-momentum gate. This is a uniform-translation benchmark at one grid spacing. High-density cases sweep speed, phase mobility, and surface tension. The surface-tension sweep scales both free-energy coefficients together so interface width stays fixed; it does not validate capillary-driven flow, wall behavior, or physical QPU execution.

At fixed interface width and speed `0.05`, surface-tension scales `0.1`, `1`,
and `10` produce relative physical-momentum errors `1.258e-7`, `1.253e-6`, and
`1.310e-5` versus the `1e-8` gate. This implicates capillary force/pressure
compensation but does not identify a term. The baseline case's summed
unweighted flow-population first moment changes by `-0.01168`; physical
`sum(rho*u)` changes by `+0.02968`.
