# Exploratory high-density D2Q9 capillary probe

This diagnostic records four parameter variants for an unmodified SRT D2Q9 solver. The 64x64, nominal 833:1 ellipse was initialized at rest with zero pressure; the run stops and records the last completed state when the solver rejects a phase field outside its bounds. No values are clipped. The report is explicitly a failure probe, not a passing high-density capillary-flow result. Density ratio alone does not fix the dimensionless capillary/inertial time scales across the four variants.
