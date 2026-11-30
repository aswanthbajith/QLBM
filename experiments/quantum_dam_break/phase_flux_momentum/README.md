# Transporting momentum with the phase current

[Current research state and pressure-balance results](RESEARCH_STATE.md)

## Frozen primary validation scope

`Physics.primary_validation()` defines the reduced primary experiment: density ratio 4:1, constant dynamic viscosity (`mu_ratio=1`), gravity on, and surface tension off. The historical default and advanced capillary operators remain available. With zero surface tension, compilation omits the phase-gradient/Laplacian and chemical-potential force circuit; the phase stencil, conservative phase source, pressure, gravity, collision, boundaries, and donor phase-current momentum coupling remain active.

## Install and reproduce

From the project root, create a Python 3.12 environment and install the framework, CPU simulator, multiphase dependency, and development tools:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[cpu,multiphase,dev]"
export PYTHONPATH="$PWD:$PWD/experiments/quantum_dam_break"
```

Run the short acceptance check with `python -m phase_flux_momentum.reduced_scope --shape 4 4 8 --steps 4 --bits 40`. Run the larger 512-cell demonstration and save its final fields using the command below. The focused regression command is `python -m pytest -q experiments/quantum_dam_break/{phase_flux_momentum,coherent_evolution,milestone38}/tests`; it passed **64 tests** in the finalization environment.

Run a quick four-step check with:

```bash
export PYTHONPATH="$PWD:$PWD/experiments/quantum_dam_break"
python -m phase_flux_momentum.reduced_scope --shape 4 4 8 --steps 4 --bits 40
```

The runner prepares the population bank once, applies connected reversible timestep oracles with no intermediate population readout, decodes the endpoint, and runs the adjoint to verify register restoration. The 40-bit four-step record matches the independent integer evaluator exactly, conserves phase mass, stays within phase bounds, and differs from the independent floating reference by at most $2.98\times10^{-11}$. Its resource estimate is 6,083,456 logical qubits, 4,852,716,544 CNOTs and 2,878,431,232 Toffoli gates. See [the 40-bit integration record](results/reduced_scope_4x4x8_4_40.json). This check is not the primary trajectory acceptance.

The complete reduced-grid trajectory command is:

```bash
PYTHONPATH="$PWD:$PWD/experiments/quantum_dam_break" python -m phase_flux_momentum.reduced_scope --shape 4 4 8 --steps 1280 --bits 40
```

At 40 fractional bits, this 128-cell, 1,280-step gate-level run had zero fixed-point disagreements against the independent integer evaluator, zero phase-mass drift, phase fractions in `[0.0001806, 0.9123531]`, and complete register restoration after reversal. Against the independent floating reference, maximum population difference was $1.14\times10^{-7}$, phase RMSE was $8.47\times10^{-8}$, maximum phase difference was $4.58\times10^{-7}$, maximum velocity-component difference was $2.48\times10^{-10}$, and maximum pressure difference was $5.87\times10^{-10}$. See [the complete 40-bit record](results/reduced_scope_4x4x8_1280_40.json) and [the 32-bit comparison](results/reduced_scope_4x4x8_1280.json). This completes the duration on a deliberately small grid; it does not establish grid convergence or agreement with laboratory dam-break data.

The 40-bit run estimates 188,684,160 logical qubits, 1,552,869,294,080 CNOTs, and 921,097,994,240 Toffoli gates for the stored-history evolution. These are custom reversible-gate simulator resource counts, not physical-QPU execution or quantum advantage.

The larger-grid demonstration uses 512 cells and 128 connected steps:

```bash
PYTHONPATH="$PWD:$PWD/experiments/quantum_dam_break" python -m phase_flux_momentum.reduced_scope --shape 4 8 16 --steps 128 --bits 40 \
  --output my-results/reduced-512x128.json \
  --field-output my-results/reduced-512x128-fields.npz
PYTHONPATH="$PWD:$PWD/experiments/quantum_dam_break" python -m phase_flux_momentum.visualize_reduced \
  my-results/reduced-512x128-fields.npz my-results/reduced-512x128.png
```

This run advances the front diagnostic from 5 to 6 cells and widens the wetted floor from 4 to 6 cells. It has zero intermediate reads, zero integer-reference disagreements, zero phase-mass drift, phase bounds `[0,1]`, and full register restoration. Its maximum population difference from the independent floating reference is $2.38\times10^{-10}$. The saved [acceptance record](results/reduced_scope_4x8x16_128_40.json), [endpoint fields](results/reduced_scope_4x8x16_128_fields.npz), and [initial/final visualization](results/reduced_scope_4x8x16_128.png) are reproducible artifacts. The visualization is endpoint-only; it does not claim intermediate readouts or a full trajectory animation.

Resource optimization is now at a documented stopping point without changing the timestep algorithm. On the 128-cell, 1,280-step case, the existing minimum 13-bank budgeted schedule estimates 7,228,288 logical qubits versus 188,684,160 for history (96.2% fewer), but requires 26,741 rather than 1,280 clean timestep-oracle applications (20.9× more gates). The packed state simulator has not executed this costly schedule at full duration. The history schedule remains the delivered-run default; checkpointing is available when memory is the limiting resource and recomputation is acceptable.

The runner also accepts `--storage pebbled`. In the earlier 32-bit four-step comparison, checkpointed and history schedules produced the same endpoint hash and zero intermediate readouts. Pebbling reduced the bank count from 5 to 4 and total logical qubits from 5,072,256 to 4,955,776 (2.3%), but increased timestep-oracle calls from 4 to 9 and CNOT/Toffoli totals by 2.25×. Here the per-step reversible workspace dominates memory, so checkpointing alone is not yet an effective resource solution.

The workspace allocator now permits a temporary route to depend on another recyclable route. It extends parent lifetimes and orders same-time cleanup child-first, so the inverse re-creates parents before children. On the reduced case this lowers the total estimate by 71,424 logical qubits (1.39%) versus the previous allocator, with 466,432 additional CNOTs and no Toffoli increase across four steps. The saved run checks the same endpoint and full register restoration after reversing both history and pebbled schedules.

Each cell holds nineteen signed hydrodynamic population words and seven signed phase population words. A perturbation can change the current across a face while leaving the phase fraction and every hydrodynamic input unchanged. This branch carries the limited phase current into the next hydrodynamic population bank. The preserved M28-based pressure and MRT formulation is available with `phase_momentum="baseline"`. Select `"donor"` for the corrected experiment or `"centered"` for the centered comparison.

## What the new operator computes

Use unit liquid density, gas density $r^{-1}$, and density contrast $b=1-r^{-1}$. For a positive coordinate link from cell $L$ to $R$, let $h^*$ be the postcollision D3Q7 populations **after** conservative flux limiting. The signed phase current, the face advection implied by the D3Q7 equilibrium and their excess mass flux are

$$q=h^*_{+d,L}-h^*_{-d,R},\qquad a=\tfrac12(\alpha_L u_{d,L}+\alpha_R u_{d,R}),\qquad D=b(q-a).$$

Here $u$ is the incoming force-corrected velocity. The advection term follows from the moving equilibrium weight $1/8$ and the velocity factor $4$. The remaining equilibrium density difference, collision, sharpening and any limiter adjustment enter through $q$. All exterior links carry zero normal mass current. Let $\operatorname{div}$ mean outgoing minus incoming link sums at a cell. The new density and an algebraic intermediate density are

$$\rho^+=\rho^n-b\operatorname{div}q,\qquad \rho^a=\rho^n-b\operatorname{div}a.$$

Let $v^B=\sum_i c_i(\Pi f^*)_i$ be the provisional raw velocity moment obtained by streaming the pressure-based MRT result through the closed tank. The new discrete condition is

$$\rho^+ v^+=\rho^a v^B-\operatorname{div}(D v_f).$$

The donor face velocity is $v_L^B$ for $D\geq0$ and $v_R^B$ otherwise. The centered choice takes their average. This target applies to the **raw population moment**. The physical velocity includes the usual half-force term. In the floating reference, density, the conservative target and the final populations are evaluated directly by separate array code. The circuit evaluates the algebraically equivalent link impulse $D(v_L^B-v_R^B)$. The donor assigns it to the receiving cell. The centered scheme gives half to each side. A constant $v^B$ gives zero correction, and unit density contrast ratio $r=1$ compiles out the coupling. Local division by $\rho^+$ converts the accumulated impulse to a velocity increment.

The D3Q19 Hermite lift is $\delta f_i=3w_i c_i\cdot\delta v$. In integer arithmetic opposite diagonal pairs receive opposite rounded increments. Each axial pair supplies the remaining first-moment ticks, and the rest population cancels their zeroth moment. Thus the integer lift preserves the local pressure sum and reproduces the requested first moment exactly. Its off-diagonal second moments vanish and each diagonal second moment can gain at most one tick through odd-parity rounding.

## What runs on the circuit

| Stage | Register operation and source |
|---|---|
| Moments and material properties | Read 26 signed population words per cell. Derive phase, raw velocity, density, viscosity and relaxation rates in `qlbm/multiphase/step.py`. |
| Interface and collision | Stencil, normalized gradient, chemical potential, force, MRT and D3Q7 collision operate on the same wires. The limiter exposes the actual outgoing phase populations. |
| New momentum transfer | `qlbm/multiphase/phase_momentum.py` routes neighbors and wall reflections, forms phase and momentum fluxes, divides by density and lifts the result into the hydrodynamic output. |
| Time evolution | `network.py`, `transport.py`, `evolution.py` and `checkpoints.py` compose the corrected output bank with the next time oracle. The non-injective dissipative update retains its predecessor reversibly. |
| Framework and observable | `qcfd.py` exposes the QCFD-Lab component to Qiskit. Explicit population wires and the framework's swap schedules supply spatial access. `observable.py` can extract regional phase mass or signed plane flux before reversing the evolution. |
| Classical support | Initial geometry, constants, initial encoding, gate compilation, gate simulation, independent float/integer validation and final decoding. Saved simulator checkpoints contain raw simulated wires. Quantum checkpointing trades gates for logical population memory inside the circuit. |

For the full baseline architecture and historical provenance, see [the parent architecture](../coherent_evolution/ARCHITECTURE.md) and [the source history](../../../../GIT-HISTORY.txt). The inherited signed-population solver, interface calculations and clean time composition were in the recovered release before this branch.

## Why this is a partial physical correction

The face construction solves the excess-current part of momentum transfer. Independent link enumeration exposes the rest. If $i$ streams from $s$ to $t$ with arrival velocity $c'_i$ (reversed for a bounced link), the remaining term in the raw total budget is

$$R=\sum_{s,i} c'_i f_i^*(s)\,[\rho^a(t)-\rho^n(s)].$$

The collision contribution is $\sum_s \rho^n(s)(j^*(s)-j^n(s))$. Closed-wall bounce contributes $-2\sum_{\mathrm{blocked}}\rho^n(s)c_i f_i^*(s)$. The new equation closes against these two terms **plus** $R$. A pressure-bearing kinetic equilibrium and its force quadrature must be considered together to interpret the absolute momentum balance. The independent pressure-offset test also evaluates a direct source-density-weighted streamer. Its quantitative behavior is in [pressure_gauge.json](results/pressure_gauge.json).

Zhan, Chai and Shi derived consistent continuum mass and momentum fluxes, a density-weighted hydrodynamic moment, moment constraints on forcing and a pressure reconstruction. Their equations 22 and 34 require more than multiplying existing populations by density. Yang and Zhang use a regularized two-distribution collision with an auxiliary force. Mirjalili and Mani motivate carrying the phase-equation mass flux in convective momentum transport. Our closed-face fixed-point correction is an adaptation for the existing pressure-based MRT solver. [Zhan et al.](https://doi.org/10.1103/PhysRevE.106.025319) · [Yang and Zhang](https://doi.org/10.4208/aamm.OA-2024-0021) · [Mirjalili and Mani](https://doi.org/10.1016/j.jcp.2020.109918)

Fakhari and colleagues supply the phase-field physical foundation and public two-dimensional periodic Fortran source. The packaged parent includes sampled comparisons to their kernels. The closed three-dimensional trajectory uses the independently coded dense classical implementation in this release. Lu and colleagues' 2026 pressure formulation identifies density/viscosity-dependent pressure deviations as a separate design issue. Its pressure closure and recursive regularization remain candidates for the next physical model comparison. [Fakhari et al.](https://doi.org/10.1103/PhysRevE.96.053301) · [Author's Fortran](https://github.com/AbbasHub/Improved_Phase-Field_LBM_2D) · [Lu et al.](https://doi.org/10.1016/j.ijmultiphaseflow.2025.105500)

## Smaller signed arithmetic

With `compact_arithmetic=True` the compiled step uses a reversible Baugh–Wooley signed partial-product sum wherever the generic rounded product is called, including shared pressure-face products and their halfway flags. The specialized inherited interface and equilibrium circuits retain their own gate definitions. For $w$ input bits and $k<w$ fractional bits, the output depends only on the low $w+k$ accumulator bits after adding $2^{k-1}$. Complementing partial products with exactly one sign bit adds a compensating constant $2^w-2^{2w-1}$, equivalent to $2^w$ modulo $2^{w+k}$. After row $j$, the positive partial sum plus both biases is less than $2^{w+j+2}$. Thus a ripple carry through at most $w+2$ bits per row suffices. The low $k$ biased bits also give the exact halfway flag. Every borrowed wire is uncomputed.

Positive power-of-two scales use a signed arithmetic shift plus the upper discarded bit as a conditional increment. A donor impulse is split onto its two possible destination words by controlled XOR. These transformations preserve the full fixed-point truth table, including negative values, ties and pre-existing output bits. The packed simulator executes X, CNOT and Toffoli operations. Independent conventional statevector tests exercise reduced widths, and the Qiskit export can be inspected independently. [Baugh and Wooley](https://doi.org/10.1109/T-C.1973.223648) · [Cuccaro et al.](https://arxiv.org/abs/quant-ph/0410184) · [Häner et al.](https://arxiv.org/abs/1805.12445)

## Reproduce the work

Install `.[cpu,multiphase]` from the extracted `qlbm-main` or use the packaged wheel with those dependencies. The installed solver has no dependency on the experiments directory. For the research executables run the following from `qlbm-main` using Python 3.12.

```bash
export PYTHONPATH="$PWD:$PWD/experiments/quantum_dam_break"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p my-results
python -m phase_flux_momentum.interventions my-results/interventions.json
python -m phase_flux_momentum.refinement my-results/refinement.json
python -m phase_flux_momentum.layered my-results/layered.json
python -m phase_flux_momentum.pressure_gauge my-results/pressure.json
python -m phase_flux_momentum.product_study my-results/products.json
python -m phase_flux_momentum.coherence my-results/dense.json
python -m phase_flux_momentum.ladder my-results/ladder.json
python -m coherent_evolution.long_run my-results/long.json --phase-momentum donor --recycle-workspace --resume-dir my-results/long-work
python -m milestone38.dam_break --shape 16 16 32 --steps 1280 --bits 48 --share-faces --recycle-workspace --phase-momentum donor --output my-results/full
python -m phase_flux_momentum.acceptance my-results/full my-results/acceptance.json
python -m phase_flux_momentum.accounting my-results/resources.json
python -m pytest -q experiments/quantum_dam_break/{phase_flux_momentum,coherent_evolution,milestone38}/tests
```

Use a new directory for each benchmark. To resume a stopped full-grid run, repeat its command with `--resume`. A change to the flux or compiler selection invalidates that checkpoint. For the compact test add `--compact-arithmetic` to the benchmark command. `coherent_evolution.native` accepts a template file and report file followed by `--steps 32 --phase-momentum donor --recycle-workspace --compact-arithmetic`. The large circuits use classical simulation of reversible logical gates. Resource totals cover a basis input, field routing and declared observables. Hardware routing, error correction and general state preparation require additional resources.

## Observable-specific checkpointing

A regional phase mass or plane flux can be added to an external register as soon as the final population bank exists. The inverse of that exact visiting sequence then restores every fluid register, including the intermediate checkpoints that were occupied at readout. For input configuration x and a digital observable O this gives the circuit action |x,0,y⟩ → |x,0,y + O(Fᵀ(x))⟩, with modular addition at the selected output width. Linearity extends the same construction to superposed inputs.

The public budgeted readout and native QCFD/Qiskit component use this schedule. Full-population evolution still uses the clean endpoint oracle. Let C(n,b) be the inherited cost of a clean bridge over n timesteps using b banks including input and output. The visiting cost within our split family is V(n,b) = min over k of C(k,b) + V(n−k,b−1). A retained left checkpoint supplies the right interval. Feasible subdivisions satisfy 1 ≤ k ≤ 2^(b−2) and 1 ≤ n−k ≤ 2^(b−2)−1. Direct streaming through n fresh destinations costs n when n < b. The complete readout applies 2V timestep oracles and one reversible observable accumulator. Small graphs are also searched independently by breadth-first search. [Bennett](https://doi.org/10.1137/0218053) · [Královič](https://doi.org/10.1051/ita:2004008)

```bash
python -m phase_flux_momentum.two_way my-results/two_way.json
python -m phase_flux_momentum.visiting resources my-results/visiting_resources.json
python -m phase_flux_momentum.visiting run my-results/visiting_long.json --steps 1280 --banks 64
python -m coherent_evolution.path_witness my-results/visiting_interference.json --phase-momentum donor --visiting
```

To compare compiled trajectories, run the full-grid command twice with `--keep-history` and distinct output directories. Add `--compact-arithmetic` to the second run. Then run `python -m phase_flux_momentum.orbit_check reference_dir compact_dir my-results/orbit.json`. The checker compares every packed population bank, detects an interior bit flip even when the endpoint matches and verifies both endpoint archives.
