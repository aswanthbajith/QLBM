# M38 | A connected two-phase quantum lattice Boltzmann timestep

M38 advances both population fields from one timestep to the next using a reversible circuit on a closed 3D lattice. The circuit takes all 19 pressure/hydrodynamic populations and all seven phase populations at every cell as input. The phase determines material properties and interfacial forces. The resulting velocity feeds back into the phase collision before both populations stream. The experiment represents gas and liquid through a shared phase fraction and mixture hydrodynamics.

Start in [QUICKSTART_M38.md](../../../QUICKSTART_M38.md) for installation, runnable commands and Git history. [RESULTS.md](RESULTS.md) gives the evidence and the open physical tests.

## Mathematical model

Use lattice units with space and time increments of one. The lattice speeds, opposite directions, weights and closed-wall bounce-back follow the M28 baseline. Let $f_i$ be the D3Q19 pressure populations and $h_i$ the D3Q7 phase populations. The zeroth and first moments are

$$
\alpha=\sum_i h_i,\quad P=\sum_i f_i,\quad \mathbf j=\sum_i\mathbf c_i f_i,\quad
p=\rho P/3 .
$$

Here $P$ is normalized pressure, $p$ is the reported hydrodynamic pressure, and $\mathbf j$ is the raw velocity moment before the force correction. In liquid-normalized units, $\rho=\alpha+(1-\alpha)/r_\rho$, $\mu=\nu_l[\alpha+(1-\alpha)/r_\mu]$ and $\nu=\mu/\rho$. All depend on the current phase registers.

**Interface.** Let $q_i=q(\mathbf x+\mathbf c_i)$ with nearest-edge extension. The M35 isotropic operators are $Dq=3\sum_i w_i\mathbf c_i q_i$ and $Lq=6(\sum_i w_i q_i-q)$. The D3Q19 weights are $1/3,1/18,1/36$ for rest, cardinal and diagonal directions. The circuit evaluates

$$
B=\alpha(1-\alpha),\quad K=4B/\xi,\quad
\mu_\phi=(48\sigma/\xi)B(1/2-\alpha)-(3\sigma\xi/2)L\alpha,\quad
\mathbf a_c=\mu_\phi D\alpha/\rho .
$$

It computes $\mathbf n=D\alpha/\|D\alpha\|$ when $\|D\alpha\|>10^{-10}$, and zero otherwise. The threshold uses the integer squared norm before rounding. The M37 integer square root with guard bits and reversible signed division supply the three normal components. At each moving D3Q7 direction $i$, the phase source is $S_i^h=w_i^h K\,\mathbf c_i\!\cdot\!\mathbf n$, with $w_0^h=1/4$, $w_{i>0}^h=1/8$ and $S_0^h=0$.

**Hydrodynamic coupling.** At each D3Q19 face let $q_i=(\rho_i-\rho)/(\rho_i+\rho)$. The pressure correction and relative density gradient are $\mathbf a_p=-\sum_i w_i\mathbf c_i q_i(P_i+P)$ and $\mathbf b=6\sum_i w_i\mathbf c_i q_i$. Define $\mathbf a_0=\mathbf a_p+\mathbf a_c-g\mathbf e_z$ and $\mathbf v=\mathbf j+\mathbf a_0/2$. The circuit forms

$$
\mathbf a=\mathbf a_0+\nu[D\mathbf v+(D\mathbf v)^T]\mathbf b,\qquad
\mathbf u=\mathbf j+\mathbf a/2,\qquad S_i^f=3w_i\,\mathbf c_i\!\cdot\!\mathbf a .
$$

**Collision.** With $d_i=\mathbf c_i\!\cdot\!\mathbf u$, the equilibria are $f_i^{eq}=w_i(P+3d_i+4.5d_i^2-1.5\|\mathbf u\|^2)$ and $h_i^{eq}=w_i^h\alpha(1+4d_i)$. Let $M$ be the orthonormal MRT basis. The two post-collision populations satisfy

$$
 f^*=f+S^f+M^T\Lambda M(f^{eq}-f-S^f/2),\qquad
 h_i^*=h_i+(h_i^{eq}-h_i)/\tau_\phi+
 (1-1/(2\tau_\phi))S_i^h .
$$

The MRT rates are zero on the four conserved modes, one on the bulk mode, $1/(1/2+3\nu)$ on five shear modes and $6/5$ on the nine remaining modes. The circuit implements the ten low-order projections as rational weighted sums and the common high-mode rate as a multiple of the identity. The independent reference builds and applies the full dense orthonormal matrix. The rest phase word receives the local rounding residue, enforcing $\sum_i h_i^*=\alpha$ in integer ticks.

**Bounded conservative transport.** At every interior axial face the high flux is $h_+^*(x)-h_-^*(x+c)$, and the low flux is $[\alpha(x)-\alpha(x+c)]/8$. A reversible OR over all sites enables correction if any high-order phase would fall outside the baseline tolerance. The circuit accumulates incoming and outgoing antidiffusive fluxes separately, divides the available phase gain/loss capacity by demand, and clips each face by its two adjacent budgets. Paired directional and rest population corrections preserve total phase. Closed-wall streaming then permutes the output words for both fields. For the gravity-driven tank a fixed hydrostatic equilibrium correction is compiled once, in pre-stream coordinates.

The conservative Allen–Cahn and pressure-based hydrodynamic formulation is grounded in Fakhari et al. The published reference uses alternatives for the phase equilibrium, stress closure and boundary treatment. M38 follows the archived M28 discrete choices above, including its flux limiter. The pinned author's 2D periodic Fortran program independently tests the operators common to the formulations. A full all-population comparison uses an independently written implementation of the same 3D discrete equations. [Fakhari et al., Physical Review E](https://doi.org/10.1103/PhysRevE.96.053301) · [Authors' Fortran source](https://github.com/AbbasHub/Improved_Phase-Field_LBM_2D)

## Quantum representation and execution

One logical qubit represents each population bit at each lattice site. Words use signed two's-complement arithmetic. Supported fractional widths are 32, 40 and 48 bits. The production run uses 51 bits per population, including the sign. Each 8,192-cell input bank therefore has 10,862,592 qubits. This explicit representation pays for each stored field bit and its connections to neighboring cells.

If $C(x)$ denotes the pre-stream update and $\Pi$ the population permutation, a step acts as $|x,y,0\rangle\mapsto|x,\Pi(y\oplus C(x)),0\rangle$. With a zero output bank this gives the next population vector. Keeping enough information about the input makes the dissipative update reversible on the extended register. All temporary arithmetic is computed, copied, and uncomputed. Word SWAPs implement streaming along the actual closed transport orbits. The signed arithmetic builds on the M28 implementation of the Cuccaro ripple-carry adder. [Cuccaro et al.](https://arxiv.org/abs/quant-ph/0410184)

| Responsibility | Origin and execution in M38 |
|---|---|
| Circuit component and streaming | QCFD-Lab Qiskit `QuantumComponent` plus the original LQLGA logarithmic-depth swap schedule, lifted onto M27 closed D3Q19/D3Q7 word permutations |
| Moment and material registers | M28 adds and property interpolation read the population bank directly |
| Nonlinear hydrodynamics | M32 force update, M34 equilibria, new signed pressure-face, stress, capillary and MRT operations |
| Interface evolution | M35 stencils, M36 polynomial, M37 normalization and directional source, followed by connected D3Q7 collision |
| Global limiter and next step | Cross-site gates compute face budgets, select flux corrections and populate the next quantum register. All transfers follow the compiled geometry |
| Initial condition, geometry, constants | Classical setup computes the initial words and fixed hydrostatic offset. The input is loaded once. The gate audit charges the exact X preparation for these known basis data |
| Output and validation | Final readout decodes 26 words per site if the whole field is requested. The benchmark observes a classical simulator copy of each bank and runs separate floating-point equations. These observations never feed the next update |
| Hardware | The native Qiskit circuits have elementary gate definitions. The large trajectory runs on a classical bit-packed gate simulator. The complete primitive circuit has only X, CNOT, Toffoli and decomposable SWAPs |

The M28 four-qubit dissipative channel remains in its original baseline. The word-register path realizes the same discrete relaxation through reversible arithmetic plus stored information. The earlier channel's measured expectation value cannot be passed directly as a coherent fixed-point word. The new basis representation also changes spatial transport from address-controlled streaming to a word permutation over the same physical neighbors. [QCFD-Lab framework](https://github.com/QCFD-Lab/qlbm)

**Two ways to carry time forward.** `storage="history"` uses $T+1$ population banks and calls the physical timestep $T$ times. `storage="pebbled"` computes a midpoint, advances from it, and reverses the midpoint calculation. Its clean final result needs $2+\lceil\log_2 T\rceil$ banks, including input and output. For the implemented split, the number of forward or inverse step calls is $J(1)=1$ and $J(T)=2J(\lfloor T/2\rfloor)+J(\lceil T/2\rceil)$. This is a circuit-space trade-off. Process restart checkpoints are a separate feature of the classical simulator. [Bennett, Time/Space Trade-Offs for Reversible Computation](https://doi.org/10.1137/0218053)

**Numerical domain.** The circuit uses the physical low-Mach domain. Initial $|f_i|,|h_i|<4$, $0\le\alpha\le1$, equilibrium velocity components lie strictly between $-1/4$ and $1/4$, and normalized pressure lies strictly between $-2$ and $2$. Density and divisors must remain positive and intermediate words must fit. The M36 polynomial builder checks the size of the rational interface-width coefficients. Bulk working words have $k+9$ bits, with wider inherited accumulators where needed. Products round ties toward positive infinity. Signed division rounds ties away from zero. Initial words and coefficients use nearest-even rounding. The independent integer checker audits narrowing on the verified small-lattice fixtures. A caller preparing arbitrary superpositions must respect the domain on each branch if it needs a physical interpretation. The underlying gate permutation exists on the entire bit space.

## Source map

Paths below are relative to `experiments/quantum_dam_break/milestone38/` unless indicated.

| File | What to read or run |
|---|---|
| `solver.py` | Public `evolve` function, input quantization, final readout |
| `step.py` | Physical parameters, both collision rules, forces, flux limiter and gate wiring |
| `gates.py`, `network.py` | Word arithmetic, elementary gate simulation, spatial CNOTs, register allocation, inverse and resource accounting |
| `transport.py` and `qlbm/components/lqlga/streaming.py` at the project root | Boundary permutations and the shared QCFD-Lab swap schedule |
| `evolution.py`, `qcfd.py` | Multistep schedules and native Qiskit export for either storage mode |
| `reference.py`, `integer_check.py` | Independent floating-point equations and word-level integer specification |
| `validation.py`, `native_check.py`, `coherence.py` | Coupling interventions, reachability of the limiter, Qiskit wire checks and a sparse-state interference test |
| `published_check.py`, `interface_study.py` | Published Fortran comparison and manufactured interface-refinement experiments |
| `history_check.py`, `accounting.py` | Reversible storage comparisons, field supply/readout, stage counts and Clifford+T accounting |
| `dam_break.py`, `checkpoint.py`, `compare_archive.py` | 3D benchmark, restartable simulator and comparison with M30/M37 |
| `tests/test_coupled.py`, `results/` | Regression tests and measured output files |

There is no encoding-independent “percentage quantum.” For this backend, every dynamical path from the two input population sets to both output population sets has a gate realization. Preprocessing, validation, simulator execution and presentation consume classical resources. `results/resource_audit.json` reports per-stage gate counts, bit supply, readout and resource estimates with an explicit denominator.
