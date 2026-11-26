# Algorithm selection and source audit

Baseline: M31 (`172db7fe947b52419e3a990f3bd74557ac0b7933`), particularly `milestone31/solver.py::decode_details` and `_collide_hydro`. The governing equations remain identical; the signed local additions, gravity subtraction and directional source projection are replaced with computational-basis reversible gates.

## Literature verified 25 November 2026

- S. A. Cuccaro, T. G. Draper, S. A. Kutin and D. P. Moulton (2004), *A new quantum ripple-carry addition circuit*, https://arxiv.org/abs/quant-ph/0410184. The MAJ/UMA ripple-carry construction already implemented and tested in M28 is reused for signed modular addition. This is the quantum algorithm actually implemented; our word sizes, clean-output construction and scratch sharing are local design choices, not the exact resource counts of the paper.
- Z. Guo, C. Zheng and B. Shi (2002), *Discrete lattice effects on the forcing term in the lattice Boltzmann method*, https://doi.org/10.1103/PhysRevE.65.046308. Physical motivation for careful forcing and half-step velocity correction. M32 retains the specific M31 velocity-based source `w_i (c_i dot acc)/cs^2`; it is not a fresh implementation of the general Guo forcing scheme.
- A. Fakhari, T. Mitchell, C. Leonardi and D. Bolster (2017), *Improved locality of the phase-field lattice-Boltzmann model for immiscible fluids at high density ratios*, https://doi.org/10.1103/PhysRevE.96.053301. Physical context for pressure/velocity separation at high density ratios. M32 does not repair inherited sharp-interface, capillary, or grid-resolution limitations.
- T. G. Draper, S. A. Kutin, E. M. Rains and K. M. Svore (2004 preprint), *A logarithmic-depth quantum carry-lookahead adder*, https://arxiv.org/abs/quant-ph/0406142. Considered alternative: shallower depth, larger ancillary workspace. Not selected because the already verified CDKM design has a simpler exact signed arithmetic path and reusable carry. No hardware-resource superiority claim.

No VQC, Carleman, HHL or amplitude-estimation replacement is warranted for these exact local sums. No new scientific novelty is claimed for the adder.

## GitHub

Remote branch `aswanthbajith/QLBM` / `research/quantum-waterfall-impact-vqc` head checked through GitHub connector: `b61e0d2ea0191a672141b8ba0fb6013ea168713a` (commit message describes bubble nucleation and bounce-back/ceiling/interface-mask fixes). Head metadata only reviewed this turn; remote code not merged or independently tested. M32 is based on the locally verified M31 archive and closed-wall transport inherited from M27. No remote edits.
