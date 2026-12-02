# Mass-conservative phase-bounds projection validation

This artifact records the optional `mass_conservative_l2` policy. A 64-step
global KKT bisection constrains the streamed order parameter, preserves total
phase mass, and reanchors phase populations with D2Q9 weights. It is a
nonlocal classical stabilization; strict rejection remains the default.

Four nominal-833.33:1 64x64 ellipse runs completed 100 steps and reduced their
aspect ratio and discrete free energy. The projection was active on 24–84
steps. An equal-area circle remained round to `2.22e-16`. A separate ten-step
4x4 scalar-loop comparison matched within `4.67e-15` for phase populations
and `1.82e-19` for flow populations. The small-grid comparison does not
validate the 64x64 hydrodynamic trajectory; that trajectory has no independent
continuum transient oracle or convergence study.

See `validation.json` for per-case metrics and limitations and
`conservative_phase_bounds_capillary_fields.npz` for the raw fields and traces.
No Qiskit simulator, QPU, or physical measurement was used.
