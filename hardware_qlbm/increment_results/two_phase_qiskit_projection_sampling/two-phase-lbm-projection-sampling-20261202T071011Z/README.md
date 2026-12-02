# Finite-shot phase-projection characterization

This artifact preserves one seeded 8,192-shot Qiskit Statevector ideal-simulator
sample for a 4x4 signed D2Q9 state. It includes the raw decoded populations,
global moment reconciliation, optional mass-constrained phase projection, and
the independent scalar-loop reference timestep.

The raw sampled phase overshot the bound by `0.04027`. The projection changed
the field by up to `0.04027` at one cell (L1 change `0.4014`). The final order
parameter differs from the deterministic scalar timestep by up to `0.05874`,
and the phase-population error is up to `0.07445`. This is one ideal-simulator
realization, not a statistical accuracy guarantee. The report separates each
reconstruction stage and includes the projection's classical global-reduction
work.

There was no noise model, backend, QPU job, or physical measurement. This
single-step result does not validate projected high-density capillary dynamics
against the continuum model. See `validation.json` and
`projection_sampling_4x4.npz` for the report and saved arrays.
