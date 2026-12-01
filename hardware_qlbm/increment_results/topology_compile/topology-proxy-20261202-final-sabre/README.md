# Synthetic D1Q3 topology compilation study

This experiment compiles the complete five-qubit preparation, uninterrupted periodic streaming, and terminal-measurement circuits against hand-defined five-node line and ring coupling graphs. It records two explicit logical-to-physical starting layouts and compares final CX/two-qubit counts and depth with the unconstrained generic-basis compilation. Ideal Statevector probabilities are checked after applying the transpiler's final wire permutation.

These graphs are synthetic and are not IBM backend targets. The results are topology sensitivity data only; they do not establish native gate costs, calibration, noise, hardware execution, or quantum advantage. The reported CX delta is not a literal SWAP count. See `topology_validation.json` for settings, per-circuit mappings, raw QPY circuits, and limitations.
