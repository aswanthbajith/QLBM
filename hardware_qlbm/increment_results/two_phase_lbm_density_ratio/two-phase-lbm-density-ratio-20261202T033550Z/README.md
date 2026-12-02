# Preserved partial density-ratio run

This timestamp directory contains the raw `density_ratio_static_drops.npz`
field file from an initial run. Report serialization then failed because the
Python JSON encoder does not accept NumPy boolean values. The simulation
finished, but this directory has no validation report and must not be used as
the complete evidence package. The workflow was corrected and rerun into the
complete `two-phase-lbm-density-ratio-20261202T033711Z/` directory; use that
report and its raw arrays for the recorded metrics.
