# Mathematical verification and acceptance contract

## Exact integer moments
Let S=2^k, let P and U_d be quantized ticks, Q_dd=round(U_d^2/S), Q_de=round(U_d U_e/S) (ties toward positive infinity). D3Q19 output is a signed numerator at 72*S. For direction c_i set m_i=12 for rest, 2 for axial directions, 1 for diagonals. Then

N_i=m_i[2P+6 sum_d c_id U_d+9(sum_d c_id^2 Q_dd+2 sum_{d<e} c_id c_ie Q_de)-3 sum_d Q_dd].

The lattice identities sum_i m_i=36, sum_i m_i c_id=0, sum_i m_i c_id c_ie=12 delta_de and vanishing odd moments imply sum_i N_i=72P and sum_i c_id N_i=72U_d exactly. This is a property of the rounded monomial representation, not an assertion that the floating-point input was represented without error. D3Q7 outputs are at 8*S: N_0=2A, N_{+d}=A+4 round(A U_d/S), N_{-d}=A-4 round(A U_d/S). Hence sum_i N_i=8A and sum_i c_id N_i=8 round(A U_d/S). Actual collision preserves conserved moments separately via the inherited MRT collision implementation.

## Independent checks
- Integer oracle: Python arbitrary-width products and integer divisions, independent of gate list execution. Compare actual gate results with exact rounding formula. Inverse and input preservation are checked by running reversed gate schedule, and all scratch wires are inspected.
- Floating comparison: original M21 equilibrium and M33 phase equilibrium evaluated on saved fields; pressure moment reconstructed as 3p/rho. Compare the 21 saved states at 40 bits, and initial/final states at other precisions. These are local input benchmarks, not M34 trajectory snapshots.
- Gate structure: control and target indices valid and distinct. Portable gate arrays contain X, CNOT, Toffoli schedules. Four complex branches tested using an independent scalar permutation interpreter.
- Full-grid endpoint one-step audit: both solvers receive the same original/final M33 population arrays and their own hydrostatic reference. This does not establish intervening dynamics.
- Prefix: identical original initial conditions, 128 steps, 129 recorded diagnostics and 3 snapshots; compare with matching M33 times and scales.
- Full acceptance: identical original initial conditions, 1280 steps, 1281 recorded diagnostics, 21 snapshots. Compare against both M33 gate and M30 independent classical backend. Require exact wet-mask and geometry history agreement against M33, phase mass and bounds, quantitative phase/velocity/pressure/population limits, and supplementary arithmetic checks. Thresholds inherited from M33, not chosen to match observed M34 results. Underlying M30 physical acceptance remains failed and is propagated unchanged.

## Computational interpretation
The reversible arithmetic circuit can act on superpositions of computational-basis input words; our local gate emulator uses exact bit-packed basis evaluation and a small sparse-amplitude check, not a dense statevector of thousands of qubits. The integrated solver still prepares local inputs and extracts outputs on the host and switches representation between arithmetic, MRT rotations, rails, and streaming. No QPU, noise model, finite-shot validation, coherent complete step or quantum speedup claimed.
