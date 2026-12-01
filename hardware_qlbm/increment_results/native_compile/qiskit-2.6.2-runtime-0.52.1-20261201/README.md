# Local generic-basis Qiskit compilation

These twelve D1Q3 circuits were transpiled locally to `rz`, `sx`, `x`, and `cx` with no backend target, coupling map, or physical-qubit mapping. The report's CX counts and depths are generic synthesis measurements, not native hardware costs. The circuit suite contains state preparation, zero through three uninterrupted streaming steps, and terminal measurement; each step count is a separate circuit. No account was queried and no QPU job was submitted. See `compilation.json` for exact package versions, settings, per-circuit metrics, and limitations.
