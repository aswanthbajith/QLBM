# 64x64 D2Q9 Laplace-pressure radius sweep

Five equal-density static drops (radii 10, 12, 14, 16, and 18) were initialized with the discrete capillary-pressure balance and evolved for 200 periodic SRT-LBM steps. The report compares each measured pressure jump to the planar-stencil `sigma/R` estimate and fits pressure against inverse radius. The varying-radius study uses one lattice spacing; it is not spatial grid refinement or high-density-ratio validation. The raw fields and full metrics are in `laplace_radius_sweep.npz` and `validation.json`.
