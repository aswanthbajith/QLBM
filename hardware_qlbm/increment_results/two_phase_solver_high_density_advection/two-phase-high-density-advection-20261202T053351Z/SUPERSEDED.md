# Incomplete validation attempt

The 100-step simulation completed and its raw arrays were written, but JSON
serialization failed because one gate was a NumPy boolean. No validation
report was produced, so this directory is not a completed experiment. The
serialization issue was fixed in
`two_phase_solver_high_density_advection_validation.py`; the rerun is stored
in a separate timestamped directory. The raw arrays are retained unchanged.
