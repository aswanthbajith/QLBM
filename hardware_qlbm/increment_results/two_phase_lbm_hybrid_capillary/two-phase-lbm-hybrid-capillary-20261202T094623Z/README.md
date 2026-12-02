# Exact-logical 64x64 two-phase capillary comparison

This experiment advances the periodic D2Q9 solver for 200 steps in both classical and exact-logical modes on a phase-amplitude-0.99 ellipse and its pressure-balanced circle control. The realized initial density contrast is about 160.6:1. The logical path uses NumPy amplitudes and exact logical streaming; it does not build or execute a Qiskit circuit. `validation.json` contains per-case physics gates, population/macroscopic agreement, and the logical resource reports. `fields.npz` preserves the initial conditions and final fields.
