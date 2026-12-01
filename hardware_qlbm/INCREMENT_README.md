# Recoverable-stage increment — 1 December 2026

Recovered the full standalone `hardware_qlbm_prototype.zip` (not the unverified Git commit c360674). The recovered source modules remain intact; new modules are separate. The original framework and earlier research approaches have not been accessed for modification. No GitHub push has been performed. All results are NumPy gate simulations. No Qiskit installation or physical IBM account is available; installation was attempted but the package index did not offer Qiskit. SDK transpilation/submission paths are untested.

## Reproduction

```
python -m pip install -r requirements.txt
python -m pip install pytest
python experiment.py
python collision_increment.py
python dam_increment.py
python qpu_increment.py
python finite_shot_increment.py --shots 8192 --repeats 32 --steps 8 --seed 20261201
python finite_shot_increment.py --shots 2048 --repeats 32 --steps 8 --seed 20261201 --output-stem finite_shot_feedback_2048
pytest -q test_increment.py
pytest -q test_finite_shot_increment.py
python export_increment.py
```

## D1Q3 collision: exact state-conditioned redistribution

System address is x (2 bits), velocity v (2 bits), phase p (1 bit). The two extra bits encode the XOR change in direction. The normalized input probability is f/(2 M_p). For each x,p independently let a be the incoming direction distribution and b the BGK target. Keep min(a_i,b_i) in place and match surplus to deficit with a greedy nonnegative transport flow F[j,i]. T[j,i]=F[j,i]/a_i is column stochastic, with empty source columns set to identity. Hence T a=b. The circuit conditionally prepares a flag d in amplitudes sqrt(T[i xor d,i]), then XORs the flag into the direction register using CX gates. Each flag's address map is injective, so marginal probabilities give exactly T a for any input phase convention, without postselection. The unitary acts on system+environment; tracing out the environment is a CPTP channel. The channel parameters are classical functions of incoming populations, so the complete adaptive map is nonlinear only through classical calculation. The environment is not assumed to be reusable coherently. No claim of nonlinear quantum speedup.

BGK uses w=(2/3,1/6,1/6), c=(0,-1,+1), equilibrium w_i rho_p (1+3 c_i u+4.5(c_i u)^2-1.5u^2). Each species uses 0<omega_p<=1, with local velocity for uncoupled collision and shared velocity u=(sum_p omega_p j_p)/(sum_p omega_p rho_p) for coupled collision. Then sum_p omega_p(rho_p u-j_p)=0, so mixture momentum is conserved; phase mass stays constant. Individual momenta may exchange. This is a reduced isothermal binary mixture, not a validated immiscible hydrodynamic collision. Tested cases are modest nonequilibrium velocities, positivity checked; no over-relaxation, transport-coefficient validation, calibrated phase diffusion or realistic water-air dynamics. Density contrast tests are encoding/collision arithmetic tests. The fixed phase-balanced masses are classical side information.

A fixed stochastic matrix preserving D1Q3 momentum for every distribution must keep the extreme left/right states unchanged, since they already attain extremal momentum. A half-left/half-right mixture could not then relax to nonzero rest probability. BGK at zero velocity does relax to rest. This rules out a universal fixed probability-linear stochastic collision with those requirements, not general quantum computation. Our state-conditioned dilation avoids that restriction but requires classical target information.

## Integrated D2Q9 proxy

The existing reduced gravity/recoloring collision target is unchanged. The new 13-qubit gate circuit prepares the incoming state, performs the local collision redistribution with four environment bits, and then streams. Exact simulator marginalization is used after each step; the next step re-prepares the state and recomputes the target classically. It is not a continuous QPU-only trajectory. The new full-link bounceback is constructed as swaps along interior directed links followed by direction reversal, so walls reverse the full velocity at the same origin; invalid codes are left unchanged. This improves the boundary model relative to specular reflection but does not independently validate continuum no-slip physics. The wall circuit has 358 seven-controlled X and 20 three-controlled X gates before decomposition. It is mathematically exact but likely unsuitable for near-term devices without a new synthesis. The recovered recoloring model uses relative downward liquid forcing, low density contrast (1.1:1), isothermal pressure rho/3, no calibrated surface tension, no hydrostatic benchmark, no independent physical validation. Fields are mass fractions, not volume fractions. Quantum and classical comparisons share the same collision target function, so they verify circuit integration, not independent physical accuracy. Momentum budget includes explicit body force and discrete wall impulse.

## QPU experiment export

`qpu_increment.py` exports five locally verified seven-qubit circuits, four of which have uniform spatial distributions allowing both position controls to be removed from collision rotations. The uniform cases have 13–18 logical gates including preparation, with up to 4 controls; the nonuniform case has 50 gates, up to 6 controls. These are multi-controlled logical gates, NOT native gate counts. First run the original transport suite before physical collision experiments.

```
python qpu_increment.py --offline-transpile
python qpu.py --backend BACKEND --suite transport
python qpu.py --backend BACKEND --suite transport --submit --shots 8192
python qpu_increment.py --backend BACKEND
python qpu_increment.py --backend BACKEND --submit --shots 8192
python qpu_increment.py --retrieve PATH_TO_SUBMISSION_JSON
```

Use a locally authorized IBM Quantum account; never share credentials. Offline-transpile checks Qiskit joint-state probabilities against the gate simulator before synthesis. Physical job submission requires explicit flags. Retrieval marginalizes the collision ancillas, stores raw counts and reports TVD, invalid-state leakage, valid reconstructed phase masses and Wilson intervals for those masses. No actual backend selection, calibration, transpilation, job ID or results exist here. No calibrated noisy simulator available; hardware acceptance remains open. See original README for existing transport runner.

## Finite-shot adaptive feedback

`finite_shot_increment.py` samples the full joint probabilities of the exact seven-qubit NumPy gate-statevector circuit, marginalizes the two collision-environment bits, reconstructs the D1Q3 populations, and feeds them into the next adaptive collision and periodic-streaming step. The scalar BGK plus exact-permutation reference is advanced independently. This is ideal multinomial sampling only: it includes no gate or readout noise, hardware calibration, transpilation, or physical QPU measurement.

Two reconstructions are reported. `raw_scale` feeds back populations using the current estimated phase-mass scales and exposes mass drift. `phase_constrained` records the raw counts and uncorrected populations, then rescales each measured phase to its known initial mass before feedback. The second mode therefore tests the stability benefit and cost of a classical conservation correction; exact phase-mass conservation is imposed by that correction, not delivered by the quantum circuit.

Reproducible runs use 32 independent trajectories of 8 steps at density ratio 10:1, with 2,048 or 8,192 shots per step. Values below are replicate means at step 8; TVD is the total variation distance of the measured system marginal from the ideal circuit marginal, and velocity error is the largest cell-wise absolute velocity difference from the independent scalar reference.

| Shots per step | Reconstruction | Final TVD | Max cell velocity error | Max phase-mass error |
|---:|---|---:|---:|---:|
| 2,048 | Raw scale | 0.0396 | 0.0947 | 1.6813 |
| 2,048 | Phase constrained | 0.0387 | 0.1022 | 5.1×10⁻¹⁵ |
| 8,192 | Raw scale | 0.0200 | 0.0498 | 1.1061 |
| 8,192 | Phase constrained | 0.0193 | 0.0476 | 5.9×10⁻¹⁵ |

The constrained runs additionally require mean per-step L1 population corrections of 0.7704 at 2,048 shots and 0.3635 at 8,192 shots. Thus the raw shot populations remain noisy, even when rescaling preserves aggregate phase mass. Finite-shot trajectory error accumulates over feedback steps and may affect later circuit parameters. These small D1Q3 results do not establish physical-QPU feasibility or validate the collision as a water-air model.

Outputs are `increment_results/finite_shot_feedback.json` and `.npz` for the 8,192-shot run, and `increment_results/finite_shot_feedback_2048.json` and `.npz` for the 2,048-shot run. JSON files contain replicate summaries and raw phase-mass measurements; NPZ files contain reference/feedback populations, phase counts, TVD, mass intervals, and correction factors.

## Files and validation

- `collision_increment.py`: coupled/uncoupled BGK and gate dilation, 128 test configurations, 8 adaptive D1Q3 steps, 12 specular D2Q9 proxy steps.
- `walls_increment.py`: full-link wall permutation, 512 basis states plus complex superposition test.
- `dam_increment.py`: 12-step full-link proxy, conservation and wall momentum balance.
- `test_increment.py`: 16 passing tests (separate from previously reported 163 tests, not recovered).
- `test_finite_shot_increment.py`: finite-shot reproducibility, decoding, and mass-correction checks; the combined suite previously reported 19 passing tests.
- `qpu_increment.py`: logical experiment export and optional untested SDK adapter.
- `finite_shot_increment.py`: ideal finite-shot sampler with raw and mass-constrained adaptive feedback paths.
- `export_increment.py`: VTI/PVD files and GIFs from all 13 recorded snapshots only.
- `increment_results/`: numerical results and exact gate counts.

Scientific next tasks: actual hardware authorization and transport runs; transpile and validate collision circuits; optimize bounceback and nonuniform conditional rotation synthesis; measure finite-shot feedback with device noise and hardware runs; validate physical viscosity, diffusion and a justified immiscible interface model; compare against physically resolved classical dam-break reference. No fully quantum or physically validated dam-break claim is made.

References for background: IBM Quantum Stinespring documentation (https://quantum.cloud.ibm.com/docs/en/api/qiskit/2.5/qiskit.quantum_info.Stinespring); Lattice Boltzmann simulation of deformable fluid-filled bodies: progress and perspectives (https://pmc.ncbi.nlm.nih.gov/articles/PMC10933750/); Consistent lattice Boltzmann model for multicomponent mixtures (https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/consistent-lattice-boltzmann-model-for-multicomponent-mixtures/63605558904B3A012BF4D19364603CBC) [background only; this implementation is not a reproduction].
