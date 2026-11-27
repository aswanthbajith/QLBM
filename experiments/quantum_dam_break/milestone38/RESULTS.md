# M38 validation and resource measurements

## 3D dam-break replay

The connected circuit advanced all 26 populations on the original 32 × 16 × 16 tank for all 1,280 steps. At 48 fractional bits the largest differences against the independently integrated 3D reference were **1.009e-10** for the hydrodynamic populations and **1.571e-10** for the phase populations. The largest per-step phase RMSE was **4.976e-11**. The comparison covers 272,629,760 population values. Temporary registers returned to zero and the original bank retained its input. [Full run record](results/dam_break_1280/report.json) · [Release verification](results/release_verification.json)

| Independent archive | Maximum saved phase RMSE | Maximum velocity difference | Maximum pressure difference | Final maximum $f$ difference | Final maximum $h$ difference |
|---|---:|---:|---:|---:|---:|
| Archived M30 classical | 4.976e-11 | 4.259e-10 | 6.099e-13 | 1.009e-10 | 1.389e-10 |
| Archived M37 hybrid | 2.096e-09 | 3.333e-08 | 3.584e-11 | 8.567e-09 | 6.126e-09 |

All 21 phase snapshots gave identical wet-cell classifications against both archives. The front, wetted floor width and remaining column height agreed at all 1,281 recorded times, including the initial state. In that order they went from **11, 8, 10** to **31, 16, 3** cells. The vertical liquid centre of mass fell from 5.578352 to 1.471110 lattice units. The total phase was the identical integer 272,416,034,492,649,962 at both ends and stayed exact at every step. The largest excursion beyond the physical phase bounds was 0 in lattice units. [Archive comparison](results/archive_comparison.json)

The first attempt ended with a progress-only record at 896 steps. The accepted run started again at step zero with new checkpoint support. It subsequently restored the complete population history and floating-point reference from committed checkpoints at steps 640 and 1,152. The final numerical evidence covers every step. [Restart provenance](results/replay_restart.json)

![M38 liquid fraction and M30 contour at three times, population errors and shear refinement.](results/validation.png)

## Coupling on a small lattice

Nine cases on a $4^3$ lattice cover pure gas, pure liquid, a uniform mixture, a curved interface, moving fluid, a seeded perturbation, a bounded-flux intervention and shear in each pure phase. The longest case advances both population fields for eight consecutive steps. Across the 31 small-grid steps the largest component errors against the independently written floating-point equations were $1.28\times10^{-13}$ for $f$ and $5.25\times10^{-14}$ for $h$. The independent equations also agreed with the archived reference implementation on these cases to $3.1\times10^{-16}$. Integer specification checks examined 29,952 output population words across the nine cases, plus 4,992 in the precision study. All matched. Reversing the complete circuits restored the input and all ancillary wires. [Small-lattice records](results/small_lattice.json)

| Single intervention | Maximum population response | Control |
|---|---:|---|
| Change a flat phase field to a curved one with gravity and initial flow zero | $3.48\times10^{-7}$ in $f$ | Setting surface tension to zero reduced the response to zero |
| Impose an initial downstream velocity of 0.012 with the same curved field | $6.73\times10^{-3}$ in $h$ | Only hydrodynamic populations changed initially |
| Replace gas with liquid while holding the initial hydrodynamic shear perturbation fixed | $1.25\times10^{-4}$ in $f$ | Equalizing both material properties reduced the response to zero |
| Add opposing phase-population perturbations at one dilute cell | Limiter activated on the first two steps | The global phase sum stayed exact in integer ticks |

The QCFD-Lab/Qiskit export of one $2^3$ step at 32 fractional bits uses 246,048 logical qubits and 95,412,260 expanded gates. Walking the native circuit agreed on all 7,280 output bits with the word-level reference. A native three-step reversible-recomputation circuit comprises 477,061,300 expanded gates. Its result, preserved input and clean workspace passed the same check. The actual local gate definitions are available through the Qiskit component. [One step](results/native_qcfd.json) · [Three steps](results/native_qcfd_three_steps.json)

An additional sparse-state experiment prepared a coherent superposition of the vacuum and a moving interface, evolved both branches twice, applied a phase flip to the $1/8$ bit in the central rest-phase word, then ran the inverse. The path-qubit interference probability switched from zero to one within $5\times10^{-16}$. The two interfering branches shared the same cleared data registers at readout. This tests phase preservation for these two branches. [Sparse interference experiment](results/coherence.json)

## Independent physical checks

The authors' Fortran driver performed three updates. Observations at times zero and two yielded 3,528 spatial samples. M38 agreed on all seven declared tests of shared operators. The maximum absolute differences were $1.43\times10^{-15}$ for the phase gradient, $2.33\times10^{-15}$ for chemical potential, $3.57\times10^{-15}$ for capillary acceleration and $2.66\times10^{-15}$ for the projected hydrodynamic equilibrium. The maximum sharpening-vector difference was $7.27\times10^{-11}$. [Comparison and thresholds](results/published_comparison.json) · [Fortran original](https://github.com/AbbasHub/Improved_Phase-Field_LBM_2D)

The normal itself needs interpretation. For 422 resolved samples with $|D\alpha|\ge10^{-4}$, its largest component difference was $1.00\times10^{-11}$. Over all samples it reached **0.99994**. The original Fortran program regularizes the denominator continuously, while the M28 family sets the normal to zero below a gradient threshold. There were 2,458 samples with the M38 threshold inactive. Multiplication by the sharpening factor suppresses the influence of many bulk normals. The full vector difference is reported separately.

Two manufactured planar tests probe the actual capillary and viscous force wires of the assembled circuit. The physical domain and the relative diffuse width are fixed while the number of cells across the normal increases. For the first test a logistic equilibrium profile has zero continuum capillary acceleration. For the second, $\mu\,\partial_z u_x$ is constant and the exact continuum acceleration correction is $\tau(\partial_z\rho)/\rho^2$. The same circuit register values agreed with independently evaluated discrete 1D formulas to $4.15\times10^{-15}$ or better. [Refinement measurements](results/interface_refinement.json)

| Normal cells | Diffuse width in cells | Spurious planar capillary acceleration, scaled RMS | Viscous acceleration correction, relative $L_2$ error |
|---:|---:|---:|---:|
| 8 | 2 | 13.652 | 27.37% |
| 16 | 4 | 3.388 | 8.26% |
| 32 | 8 | 0.906 | 2.16% |

The capillary column reports $n^2 a_c/\sigma$ over the interior test band. The observed orders over the last refinement are 1.90 for the capillary residual and 1.94 for the viscous correction. These experiments test spatial consistency on prescribed smooth fields. The earlier evolving dam-break grid study gave a nonmonotonic centre-of-mass sequence. Its layered-channel analysis also found a substantial reconstructed shear-traction jump. The spherical-droplet pressure test, material/momentum-flux consistency and laboratory impact loads remain open physical validations. [M37 grid and stress investigation](../milestone37/README.md) · [M30 physical benchmarks](../milestone30/README.md)

## What the resource estimates count

The 8,192-cell circuit has a 10,862,592-qubit population bank and 347,766,784 shared working qubits. One forward step with all material coefficients, hydrostatic background, spatial wiring, limiter and streaming costs **189,185,683,584 logical gates**. The largest consumers are face pressure and relative density gradients (31.64%), D3Q19 equilibrium plus collision (22.92%) and the velocity predictor plus viscous stress (16.45%). These are fractions of the actual X/CNOT/Toffoli count for one full-grid step.

| Full 1,280-step architecture | Stored population banks | Forward or inverse timestep applications | Logical qubits | X/CNOT/Toffoli gates before loading |
|---|---:|---:|---:|---:|
| Keep each step | 1,281 | 1,280 | 14,262,747,136 | 242,157,674,987,520 |
| Recompute intermediate steps | 13 | 72,171 | 488,980,480 | 13,653,719,969,940,864 |

The second row is a full-grid resource projection. Its gate path was executed and reversed on smaller lattices for 3, 5 and 8 steps, producing identical population words to storing every step. Preparing the known tank field costs a further **3,569,418 X gates**. Reading every final population costs **10,862,592 one-bit measurements**. With Qiskit's elementary exact Toffoli decomposition, the first row requires **662,966,076,702,720 T or T† gates** before hardware routing or error correction. No general quantum memory, compressed amplitude loader or free field readout is assumed. [Stage counts and field costs](results/resource_audit.json) · [Time–space experiments](results/history_cost.json)

All hardware resource numbers refer to logical circuits. The trajectory is computed by a classical simulator specialized to basis-state permutations. Hardware runtime, physical qubit count, quantum advantage and experimental agreement have yet to be demonstrated.

## Regression status

The M38 suite passed all 17 tests. All 50 upstream LQLGA unit tests passed. The historical CPU environment reproduced 421 passes and 16 optional skips. With Qiskit 2.1.0 installed, 439 historical tests passed after correcting an M4 validator that compared floating-point probabilities with exact dictionary equality. Its corrected check bounds both the deviation from unit target probability and the total probability of any incorrect result.

Two historical M2 D2Q9 checks were exercised separately. The upstream occupancy-collision parity test fails because the archived QCFD-Lab operator raises an unsupported-discretization exception for D2Q9. The older single-cell density-matrix test exited with status 137 before producing a result. These are outstanding historical checks. The M38 pressure/phase population collision has its own independent numerical, Qiskit and reversibility tests. [Regression record](results/regression.json)
