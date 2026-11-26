# M33 — quantum orthogonal MRT basis transforms

## Scope
Replace forward and inverse population/moment transforms in both actual D3Q19 hydrodynamic and D3Q7 phase collision paths. All M32 arithmetic, dual-rail relaxation, forces, equilibrium, limiter, transport, geometry and physical calibration remain unchanged. This is a candidate until the full trajectory passes `acceptance.py`. Physical acceptance remains failed (M30).

## Method
The inherited real matrices M19 and M7 satisfy M M^T = I. Pad to dimension 32 and 8 with an identity on unused directions. Offline Givens elimination reduces M to diagonal signs. Apply signs and reverse elimination rotations; implement each two-level rotation by a Gray-code sequence of pattern-controlled X gates, a pattern-controlled RY, and inverse X sequence. Negative controls are represented explicitly in optional Qiskit export. Basis phases apply a sign to one selected label. Forward transform is U=M⊕I, inverse is U†. No new fixed-point rounding and no postselection in this basis-change stage. In the simulator each gate updates only its two selected direction amplitude rows (or one sign row); position labels are spectators. A host norm and exact signed amplitude readout restore population units; dissipative rail preparation/readout and collision accumulation are still classical. This is not coherent multistep evolution. The 5 and 3 direction qubits do not include the 13 position qubits, state preparation, measurement or hardware decomposition costs.

## Reproduce
From `qlbm-main/experiments/quantum_dam_break`, with historical tested dependencies:

```bash
bash milestone33/reproduce.sh --full-regression
```

`angle_audit.py` measures ideal-angle discretization sensitivity; `export_circuits.py` produces a portable logical gate manifest and checks its independent bit-mask semantics. `audit.py` tests every basis state, complex superposition, padding, inverse, norm, and all 8192 final populations of M32. `state_audit.py` compares one complete step from the original initial and final M32 population states. `tests` includes local collision invariants, exact frozen hydrostatic equilibrium, 32-step small-grid integration, optional native Qiskit matrix checks. `run.py gate` replays the original 1280-step M32 configuration. `acceptance.py` requires matching full trajectory and histories against M32 and M30 classical reference. `render.py` uses matched times and field scales. To reproduce the explicitly partial original-grid smoke test: `python milestone33/run.py gate --max-steps 128`, `python milestone33/prefix_acceptance.py`, `python milestone33/render_prefix.py`. This test is not full acceptance. Full regression and rendering are separate from independent physical validation. No QPU execution or quantum advantage asserted.
