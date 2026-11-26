# M37 connected interface arithmetic and validation repairs

This continuation adds a coherent local gradient, normalization and phase-source circuit to the recovered M36 dam-break project. It repairs the original phase-source comparison and the shared M36 runner, and includes six grid experiments and a sharp-interface stress study.

The opt-in ConnectedDamBreak backend completed all 1,280 steps on the 32 × 16 × 16 tank. The independent checker passed ten numerical criteria against saved M36 and ten against the classical reference. The historical suite plus the new regression cases passed 421 tests, with 16 optional skips.

## Run and verify

Use Python 3.12 with the packages in requirements.txt. Run the following commands from experiments/quantum_dam_break with that directory on PYTHONPATH.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD"
python -m milestone37.run
python -m interface_source.compare milestone37/results/gate_1 milestone36/results/gate_1
python -m interface_source.compare milestone37/results/gate_1 milestone30/results/reference_1
python -m milestone37.independent_compare milestone37/results/gate_1 milestone36/results/gate_1 milestone30/results/reference_1 milestone37/results/independent_comparison.json
python -m milestone37.audit milestone36/results/gate_1 milestone37/results
python -m pytest -q .
```

For a short run use `python -m milestone37.run --max-steps 64`. A prefix comparison requires saved baseline populations at the same timestep. This release includes `milestone36/results/gate_1_prefix_64`. The comparison command finds it beside the full M36 baseline. For another timestep, run `python -m milestone36.run gate --max-steps N` or supply `--endpoint-baseline PATH` to the comparator.

The runner records a running status before initialization and writes success only after numerical and VTK outputs are ready. It locks each run destination, archives an earlier generation in `previous_runs`, and stages new files in a temporary directory. A failure writes the original exception and progress into report.json, then raises the exception. A hard process termination leaves a running record that the validator rejects. Every completed run has a new run_id. Existing consumers can still read fields.npz, final_populations.npz, history.csv and report.json at their usual paths.

## Fixed-point algorithm

Let S = 2^48. Input A_i is round-to-even(S α_i). The M35 gradient numerator G has physical scale 12S. The squared norm and exact cutoff are

```text
N = Gx² + Gy² + Gz²
active = N > floor((12S)² / 10²⁰)
R = isqrt(N × 2^64)
Qd = sign(Gd) × floor((abs(Gd) × S × 2^32 + floor(R/2)) / R)
B = floor((A0 × (S − A0) + S/2) / S)
Pd = floor((Qd × B + S/2) / S)
```

When active is false all normal and source outputs are zero. The root has 32 guard bits so truncating it retains accuracy near the cutoff. The three Q outputs carry normal components at scale S. The six moving sources carry ±Pd at physical scale 1/(2 ξ S), which equals W_i K_phi n_d for D3Q7. The resting source is zero. Changing constant ξ changes this decoding scale.

The restoring square-root stage builds R from its high bit down. Testing bit j subtracts (2R + 2^j)2^j from the running remainder, recording whether the subtraction succeeded. The division stage similarly tests shifted R against the numerator. Computation is reversed after copying each result, preserving all inputs and clearing work registers.

All 19 input values enter once. Gradients, full-width squared norm, threshold, root, quotients and polynomial products remain on circuit wires until the source is ready. M36 still computes a separate gradient and chemical potential for the capillary calculation. The connected source repeats the gradient locally to maintain a direct register connection through its normalization stage.

## Verification and cost

The circuit matched an independent fixed-point reference on all 172,032 saved cell states. Additional near-cutoff and random cases covered 24, 32, 40 and 48 fractional bits. The production audit checked input preservation, workspace cleanup and inverse execution. A separate sparse simulator checked a four-branch complex superposition.

At 48 bits the local circuit requires 2,740 logical qubits and 1,034,751 logical gates, including 464,202 Toffoli gates. Its logical dependency depth is 690,457 under unit-duration all-to-all logical gates. The host loads 950 input bits per cell and reads 300 source bits per cell. It may also read 151 normal and flag bits. Ideal computational-basis input produces a deterministic output in one noiseless shot. Actual hardware noise, connectivity, error correction and repeated shots require additional resources.

The measured median source call on 8,192 cells took 74.68 ms including gathering, packing, gate execution and decoding. The vectorized classical stencil/normal/source call took 0.788 ms under the same timing experiment. These source-call times are separate from complete timestep times. Independent medians for stages need not sum to the median total.

The 22-operation inventory used by the previous audit now has 15 circuit-backed operations and seven host operations, or 31.8% classical by equal-weight component count. Neighbor data access, capillary acceleration, face-pressure correction, viscous contraction, collision/source assembly, hydrostatic bookkeeping and the conservative limiter remain host calculations. The measured execution uses a classical computer throughout.

## Grid and stress investigation

```sh
python -m milestone37.grid_study milestone37/results 0.5 0.75 1 1.25 1.5 2
python -m milestone37.stress_study milestone37/results
python -m milestone37.summarize
```

The six grids use matched SI properties, initial physical geometry and diffuse-interface width. The physical target time is 0.31681 s. Grids of 16 × 8 × 8, 24 × 12 × 12 and 32 × 16 × 16 complete. Grids of 40 × 20 × 20, 48 × 24 × 24 and 64 × 32 × 32 cross the existing speed guard earlier. The fastest cells at those crossings contain only 0.13–0.15% liquid. All six grids can be compared at 0.20593 s. The vertical centre-of-mass sequence is nonmonotonic, so an observed convergence order cannot be inferred from this experiment.

The channel study uses a piecewise analytical solution with continuous shear traction and no-slip walls. Stress is reconstructed separately on each side from the closest three velocity samples using a quadratic fit. At height 32, the current closure has 39.53% velocity-profile error and a reconstructed stress jump of 34.25% of the analytical lower-wall shear. The harmonic-face candidate reduces those measures to 5.03% and 23.40%. Its stress mismatch persists as the grid is refined. The small exact interface shear makes normalization by that shear ill-conditioned, so the comparison figure uses the lower-wall shear scale. These results support further work on local momentum transport.

The existing physical-acceptance failures remain open. Numerical equivalence is accepted for the new operator in this model. The grid and stress experiments quantify limitations that the new operator inherits.
