# Recovered research checkpoint

The preserved fixed-point D3Q19/D3Q7 algorithm is available through `qlbm.multiphase.build` and `evolve`. The research branch is `research/phase-flux-momentum`. Its saved parent `e07d4f1292b0c082a8ce39c4f7feb75a9ff1ac29` was recovered from a verified Git bundle. The later pressure work was reconstructed from the session record following a workspace restart and verified again. Earlier M28–M37 snapshot tags identify recovered source trees. Historical author commit identifiers that appear only in provenance are not substitutes for Git objects.

## Pressure and phase bounds

Use `pressure_transport="balanced", phase_momentum="donor"` for the experimental closed-link pressure scheme. With $P=\sum_i f_i=3p/\rho$, the pressure carried from source $x$ to receiver $y$ is $w_i[3p_y/\rho_y^{n+1}+6(p_x-p_y)/(\rho_x^n+\rho_y^n)]$. The equivalent circuit reuses the face contrast times $P_x+P_y$ and adds the density-change term from the arrived phase bank. Closed-wall bounce gives $x=y$. A uniform pressure offset changes neither the kinetic residual nor the pressure difference. The experimental integer limiter truncates diffusive fluxes toward zero and rounds permitted anti-diffusive magnitudes down. Two directed increments add to the exact flux change even on odd ticks. The original timestep and its historical background offsets remain available under the default settings.

At 48 fractional bits, the 64-layer stationary-interface test gave a final peak speed of $1.553\times10^{-12}$ in lattice units. The previous result was $6.264\times10^{-5}$. A nonuniform pressure drove the predicted momentum to within $1.877\times10^{-14}$. Over 32 consecutive gate timesteps, a $10^{-5}$ pressure offset changed velocity by at most $1.278\times10^{-12}$. Phase mass and integer bounds were preserved, the adjoint restored all registers, and the floating comparisons covered 798,720 population values. See `results/balanced_pressure.json` for costs and inputs. The large circuits use classical simulation of reversible gates. Conventional Aer and Qulacs checks cover a reduced rounding circuit.

The curved-interface pressure balance is open. The paired-face capillary candidate on $32^3$ reduced the density-weighted frozen-force residual from 0.005974 to 0.001555. A controlled 16³/32³ independent-reference sweep now records three pressure starts and verifies nonempty sampling regions. At 32³ over 192 steps, a sharp Laplace-pressure initialization gives a late-window mean jump of 1.006–1.012 times $2\sigma/R$, compared with 1.264–1.270 from zero-pressure starts. The corresponding late-window range remains about 0.51–0.55 times the target jump and the peak spurious speed is $3.6$–$4.2\times10^{-6}$. Diffuse-phase pressure starts underpredict the mean jump by about 10%. Thus a correctly initialized comparison improves mean-pressure accuracy but does not establish stationary curved-interface force balance. See `results/droplet_initialization_sweep.json`. These remain classical screening experiments; no candidate capillary operator has been adopted by the quantum circuit. The 1,280-step production replays validate the preserved donor solver with original pressure transport.

## Reproduction

From the repository root, install the multiphase dependencies and put the repository and `experiments/quantum_dam_break` on `PYTHONPATH`. Then run the focused tests and finite-lattice checks.

```sh
python -m pytest -q experiments/quantum_dam_break/phase_flux_momentum/tests
python -m phase_flux_momentum.balanced_pressure pressure.json
python -m phase_flux_momentum.capillary_balance capillary.json
python -m coherent_evolution.path_witness interference.json --phase-momentum donor --pressure-transport balanced --visiting
```

[Measured pressure results](results/balanced_pressure.json) · [Capillary screen](results/capillary_balance.json) · [Discrete force-balance reference](https://arxiv.org/abs/2012.11075) · [Phase-field model](https://doi.org/10.1103/PhysRevE.96.053301).
