# 4x4 variable-density D2Q9 phase-field LBM cross-check

`kinetic_step_4x4.npz` preserves four reference-density cases, their input/output distributions, and decoded fields for the vectorized and independent scalar-loop updates. `validation.json` records per-case parameters, relaxation times, numerical errors, and scope limits. These are implementation checks on a smooth weak-composition field, not resolved-interface or hardware results.
