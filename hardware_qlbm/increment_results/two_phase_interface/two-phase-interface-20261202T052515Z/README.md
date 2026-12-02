# Continuum two-phase interface validation

`interface_fields.npz` preserves the planar-interface and static-drop fields. `validation.json` reports a one-step stationary planar slab, a static circular drop at three spatial resolutions over a fixed physical domain, the analytical surface tension, the sharp-interface Laplace estimate, and an independent radial diffuse-Korteweg pressure integral for the initialized tanh profile. This validates only the classical spectral NSCH backend. It does not validate the separate population LBM, dynamic wetting, dam-break flow, or quantum/QPU execution.
