# M34 — numerically accepted quantum equilibrium arithmetic

## Method
D3Q19: reuse six rounded signed monomials ux^2, uy^2, uz^2, ux*uy, ux*uz, uy*uz. Compute numerator `m_i*(2P+6 c_i·u+9 (c_i·u)^2-3 u·u)` in ticks at scale 72*S, with m_i=12,2,1 for rest/cardinal/diagonal. Each monomial is rounded separately at S=2^k. D3Q7: compute three alpha*u components and return numerators at scale 8*S. Opposite-direction symmetry gives exact zeroth and first moments for quantized inputs (phase first moment is the rounded alpha*u product). Use signed controlled shift-and-add and compute-copy-uncompute. Registers retain inputs, and all workspace returns to zero. No classical polynomial or lookup table in the gate backend; host input quantization, output scale conversion, and other stages remain classical. Circuit simulation is bit-packed basis-gate execution, not physical QPU execution. For X/CX/CCX circuits exact basis mapping implies coherent permutation of amplitudes, but no full statevector simulation is claimed.

## Acceptance
The full M34 1280-step trajectory passes all 15 numerical acceptance criteria using the reference-width 40-bit equilibrium circuits; underlying M30 physical acceptance remains failed. M33 and M30 are retained as matched references. Do not interpret the 128-step prefix as a full collapse. Actual saved M33 snapshots are used as local arithmetic benchmark inputs, not as newly simulated M34 snapshots. The endpoint one-step audit uses M33 populations. The new hydrostatic reference uses the same backend. No changes to the physical equations, limiter or boundary conditions.

## Reproduce
From `qlbm-main/experiments/quantum_dam_break`, with the historical tested dependencies:
```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q milestone34/tests
python milestone34/audit.py
python milestone34/state_audit.py
python milestone34/run.py gate --max-steps 128
python milestone34/prefix_acceptance.py
python milestone34/render_prefix.py
# Full replay (required before acceptance; separate output directory)
python milestone34/run.py gate
python milestone34/acceptance.py
```

## Compact widths and independent circuit check
`compact=True` reduces input widths using |P|<2, |u_d|<1/4 and -1/S<=alpha<=1+1/S. The signed pressure/phase word uses k+2 bits and each velocity word uses k-1 bits. The largest D3Q19 output numerator (rest) is bounded by (48+6.75)S plus negligible product rounding (<64S), so k+7 signed bits suffice; the D3Q7 outputs are bounded by 2S+O(1) (<4S), so k+3 bits suffice. The compact polynomial scratch widths are k-2 for velocity products and k for phase products, with full-width product accumulators before rounding. Modular sums are exact within the final bounded domain. `compact_audit.py` compares every saved M33 snapshot and domain-edge combinations. The full replay uses the more conservative reference widths, not the compact option. `sparse_audit.py` independently applies every gate to four complex-amplitude basis branches and reverses the permutation. `export_circuits.py` creates portable logical gate schedules in NPZ format and verifies the wire indices and control/target separation. Use the existing `.qiskit()` circuit builder if Qiskit is installed. Qiskit is not present in the tested environment.

`render.py --prefix` renders all nine 3-frame prefix animations with full-baseline field scales. `verify_outputs.py --prefix` verifies the VTK arrays and frame counts. Full-run render and output validation omit the prefix option. `plot.py` selects full results only if `acceptance.json` actually passes.

`resource_depth.py` additionally reports ideal logical ASAP depth (gates sharing a wire remain ordered); these counts do not represent native or fault-tolerant execution depth. The gate manifest is an exact reversible circuit specification; a simulator need not allocate a 2^1574-dimensional statevector to test its basis permutations.

## Completed results
The original-grid 1280-step replay completed with zero wet-mask disagreements and identical front, floor-width and column-height histories against M33. Maximum snapshot phase RMSE 1.246023859818059e-10, maximum velocity-component difference 5.281961534819857e-10, relative phase mass error 4.7691759496449714e-14. The 21 focused tests and full historical regression (361 passed, 16 skipped) passed. Compact widths pass local exact equivalence but were not used for the full replay. See `results/acceptance.json` for numerical/physical separation.
