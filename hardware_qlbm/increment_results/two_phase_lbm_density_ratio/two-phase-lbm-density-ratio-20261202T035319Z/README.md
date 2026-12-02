# 64x64 variable-density D2Q9 static-drop check

Three periodic static drops use nominal material density ratios 10, 100, and 833.33. Each starts from the least-squares capillary-pressure field and is evolved for 200 SRT-LBM steps. The report retains the resolved density ratio from the finite bulk amplitude, initial and final physical hydrodynamic pressure jumps, an integer-shell radial-mean interface location, phase/mass bounds, and the initial pressure-balance residual. This checks one static equilibrium, not high-density dynamic-flow stability or grid convergence.
