# Two-phase population evolution

## State and step

At each site, nineteen signed words hold the pressure-based hydrodynamic populations and seven hold the conservative phase-field populations. Both gas and liquid use both distribution families. The phase fraction sets the local density and dynamic viscosity. One population bank needs \(26N(k+3)\) qubits for \(N\) sites and \(k\) fractional bits.

Let \(a=\sum h_i\), \(P=\sum f_i\), \(j=\sum c_i f_i\), \(\rho=a+(1-a)/r_\rho\), and \(\mu=\nu_l[a+(1-a)/r_\mu]\). Density is scaled to unit liquid density. The hydrodynamic pressure is \(p=\rho P/3\). Lattice derivatives use D3Q19 weights, componentwise edge extension, \(D a=3\sum w_i c_i a_i\) and \(L a=6(\sum w_i a_i-a)\).

| Stage | Implemented dependence and gate representation |
|---|---|
| Material moments and capillarity | The chemical potential is \(48\sigma a(a-1)(a-1/2)/\xi-3\sigma\xi L a/2\). Capillary acceleration is \(\mu_\phi D a/\rho\). Signed multiply, divide, add and stencil registers connect directly. |
| Pressure, gravity and stress | Per-face contrast \(q_i=(\rho_i-\rho)/(\rho_i+\rho)\) gives pressure acceleration \(-\sum_i w_i c_i q_i(P_i+P)\) and relative gradient \(6\sum_i w_i c_i q_i\). The symmetric velocity-gradient contraction uses predicted velocity, then the corrected acceleration gives \(u=j+F/2\). |
| Hydrodynamics | The second-order pressure equilibrium is \(w_i[P+3c_i\cdot u+4.5(c_i\cdot u)^2-1.5u^2]\). MRT uses four conserved modes, trace rate 1, shear rate \(1/(1/2+3\mu/\rho)\), and higher rate 1.2. The directional force is \(3w_ic_i\cdot F\), with the inherited trapezoidal source correction. |
| Phase equation | \(h_i^{eq}=v_i a(1+4c_i\cdot u)\), \(S_i=v_i(c_i\cdot n)4a(1-a)/\xi\). The normal is computed by squared norm, guarded root, threshold and signed division. A global guard and face flux corrections preserve phase bounds and mass in the tested runs. |
| Streaming and closed walls | The 26 postcollision words pass through a fixed permutation compiled to SWAP layers. Links encountering a wall bounce back into the opposite direction. Clamped stencil neighbors and bounced populations have different boundary rules. |
| Classical support | Initial fields, public geometry and material coefficients, optional hydrostatic background table, compilation, gate simulation, independent references, analysis and file export. During replay, monitoring reads copies for validation. Population values for the next step come from the existing simulated wires. |

The full fixed-point rounding order, guard thresholds and contraction are executable in `qlbm/multiphase/step.py` and `kernels/`. The independent floating equations are in `milestone38/reference.py`. For initial qubit superpositions the same gates act linearly on superpositions of **whole population configurations**. There is no arbitrary nonlinear map on a single amplitude-encoded state.

## Coherent time and space trade-off

The elementary unitary computes collision \(C\), copies its result, uncomputes its scratch and streams by a permutation \(\Pi\). On initialized scratch its action is
\[
 |x,y,0\rangle \mapsto |x,\Pi(y\oplus C(x)),0\rangle .
\]
On a zero target the result is \(F(x)=\Pi C(x)\). Its adjoint inverse-streams the target before undoing the computation. No physical inverse of the dissipative fluid map is assumed.

The clean checkpoint oracle maps \(|x,0,0\rangle\) to \(|x,F^T(x),0\rangle\). With \(p\) spare banks beyond the start and endpoint, choose a split \(j\) minimizing
\[
 C(T,p)=\min_j\,[C(j,p)+C(T-j,p-1)+C(j,p-1)] .
\]
The first call briefly borrows the still-empty destination. The middle call fills that destination. The last call undoes the left checkpoint with one fewer available bank. Adjoint execution reverses the three gate sequences and their directions. Base cases are \(C(1,p)=1\) and a linear chain costing \(2T-1\) when all intermediate states fit. This optimization applies to the implemented split family. Small exhaustive searches are reported separately. Population information still occupies the original input and the output. All additional banks and word scratch return to zero.

An optional downstream volume oracle adds each signed \(h_i\) of a selected region into a modular register of \(k+\operatorname{bitlength}(|R|)\) bits. The final physical sum lies in \([0,|R|2^k]\). Each signed CDKM summand restores its input and carry. Running the time adjoint after the sum leaves the initial populations and the observable. For a superposition they can be entangled. Dividing the measured integer by \(2^k\) gives liquid volume in cell units.

## Exact reuse of shared faces

Write \(S=2^k\). Signed division rounds ties away from zero, so reversing a face changes the sign of the represented contrast exactly. For integer product \(z\), multiplication uses \(R(z)=\lfloor(z+S/2)/S\rfloor\). Consequently \(R(-z)=-R(z)+[z\bmod S=S/2]\). The added quantum flag detects a zero low word in the already biased double-width accumulator. It handles halfway products of either sign. Reversing a rounded product by negation alone fails there. A nominal diagonal may become a cardinal direction after clamping at a wall. Routing uses the actual two endpoints, and self-links contribute zero.

## Sources, execution and artifacts

| Path within the source tree | Role |
|---|---|
| `qlbm/multiphase/solver.py`, `step.py` | Public basis-state evolution and complete gate compiler. |
| `qlbm/multiphase/kernels/`, `gates.py`, `shared_faces.py` | Existing fixed-point kernels, signed products and face sharing. |
| `qlbm/multiphase/network.py`, `lattice.py`, `transport.py` | Physical wire layout, gate simulation, original M28-family wall topology and upstream structured swaps. |
| `qlbm/multiphase/checkpoints.py`, `evolution.py` | Memory-budget optimizer and the original two schedules. |
| `qlbm/multiphase/qcfd.py`, `observable.py` | Native QCFD/Qiskit step and hierarchical repeated circuit, plus regional phase summation. |
| `qlbm/components/`, `qlbm/infra/`, `qlbm/lattice/` | Original QCFD-Lab components, compiler, runners and quantum lattice representations. |
| `experiments/quantum_dam_break/milestone28` through `milestone38` | Preserved history and earlier entry points, the independent solver, gates and validation datasets. Earlier low-level import paths re-export the promoted kernels. |
| `experiments/quantum_dam_break/coherent_evolution/` | Current verification, physical diagnostics, time and memory studies, reduced Carleman experiment and numerical records. |

The compressed native template stores Qiskit instruction types, per-instruction wire arguments, offsets, X/CNOT/Toffoli kernel definitions and adjoint flags. Its JSON companion lists every timestep application at 32 steps. The independent scalar walker consumes the serialized representation. The OpenQASM files contain the two reduced four-qubit dilations. Aer and Qulacs statevector tests cover tractable circuits. No full-width dense statevector or physical hardware is required by the basis-register simulator.

## Local workspace recycling

The compiler in `qlbm/multiphase/workspace.py` computes a lifetime for each temporary routing or constant-load group. A group is eligible when it has a unique initializing write, its parents have finished changing, and its parents can be kept until its inverse load executes. The compiler accounts for arithmetic consumers, narrowing guards, offline force probes and the final output copy. Distinct target masks used to assemble a wall face share a destination and are excluded from early erasure.

For a routed value \(v=L(x)\), the load is an XOR oracle on its initially clear workspace. After the final forward consumer, applying the load again gives \(|x,L(x),y\rangle\mapsto|x,0,y\rangle\), even if \(x\) and \(y\) are entangled. A freed physical plane can then be assigned to the next disjoint interval. The mirrored half of the timestep reconstructs each released word in exactly the reverse order before undoing its consumers. Compilation depends only on circuit structure, geometry and public constants. The new schedules introduce X and CNOT gates and preserve the nonlinear Toffoli count. The independent fixed-point checker, arbitrary dirty-target inverse, sparse complex paths and a serialized native Qiskit circuit all exercise the allocator.

## A physical sensitivity the exact circuit preserves

At fixed \(f\) and cellwise \(\alpha\), the current hydro collision has the same inputs for any rearrangement among the seven phase populations that preserves their sum. Such a rearrangement can alter the streamed mass flux. An interior, opposing rest/+z perturbation changes the phase in two cells while leaving the next hydrodynamic populations identical. For a sheared state, the measured difference in raw streamwise momentum is exactly

\[
 \Delta M_x=(1-1/r_\rho)\sum_s\Delta A_s J'_{x,s}/2^{2k},
\]

where \(A\) and \(J'\) are unscaled integer phase and local first-moment ticks. Equal-density and uniform-velocity controls give zero raw difference. The corrected physical momentum is evaluated separately with the half-force velocity. This test is restricted to the specified non-equilibrium initial states. A consistent mass/momentum formulation would have to transport momentum with the same phase flux, including any flux-limiter correction.

## Direct measurement of the limited phase flux

For neighboring sites on either side of a plane normal to direction \(d\), the net positive transfer during the final streaming step is
\[
Q_d=\sum_{s\in\mathrm{plane}}[h'_{+d}(s+e_d)-h'_{-d}(s)].
\]
The primes denote the streamed populations at their receiving sites. Local phase collision and flux correction conserve the zeroth moment. All links outside a closed tank reflect. Summing the continuity equation on the high-index side therefore gives \(Q_d=M_{\rm high}(t)-M_{\rm high}(t-1)\), including steps that activate flux correction. This identity needs neither the velocity model nor an estimate of the interface current from its gradient.

The installed `PhasePlaneFlux` class applies reversible signed addition and its adjoint to the final population wires. `evolve(..., flux_plane=("x", 11))` gives signed integer ticks crossing from x=11 to x=12 during the last step. The paired directions use the actual streamed phase field. The circuit can undo the evolution after writing the scalar. On the 256-face section of the production grid it uses 60 result bits, 10 clean ancillas, 132,096 CNOT and 61,440 Toffoli gates beyond evolution. `flux_balance.py` checks the sum against independent changes in regional phase mass. A future change to the momentum equation would also need the local face velocities and a derivation of its wall and collision terms.
