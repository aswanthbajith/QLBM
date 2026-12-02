"""Small optional Qiskit helpers shared by the solver and QLBM adapter."""
from __future__ import annotations

import numpy as np


def append_controlled_x(circuit, gate) -> None:
    """Append one X permutation gate, preserving the declared control state."""
    from qiskit.circuit.library import XGate

    if not gate.controls:
        circuit.x(gate.target)
        return
    if len(gate.controls) == 1 and gate.values[0] == 0:
        control = gate.controls[0]
        circuit.x(control)
        circuit.cx(control, gate.target)
        circuit.x(control)
        return
    if len(gate.controls) == 1:
        circuit.cx(gate.controls[0], gate.target)
        return
    ctrl_state = sum(value << bit for bit, value in enumerate(gate.values))
    operation = XGate().control(len(gate.controls), ctrl_state=ctrl_state)
    circuit.append(operation, [*gate.controls, gate.target])


def build_circuit(amplitudes: np.ndarray, gates=()):
    """Prepare a supplied known state and append the signed-population stream.

    State preparation is classical input loading. This helper creates a
    simulator/inspection circuit; it does not provide a scalable state
    preparation algorithm or submit a QPU job.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation

    values = np.asarray(amplitudes, dtype=np.complex128)
    if (
        values.ndim != 1
        or values.size == 0
        or values.size & (values.size - 1)
        or not np.isfinite(values).all()
    ):
        raise ValueError("amplitudes must be a finite, nonempty power-of-two vector")
    norm = float(np.vdot(values, values).real)
    if abs(norm - 1.0) > 2e-12:
        raise ValueError("state-preparation amplitudes must be normalized")
    n_qubits = values.size.bit_length() - 1
    circuit = QuantumCircuit(n_qubits)
    circuit.append(StatePreparation(values), range(n_qubits))
    gate_list = tuple(gates)
    if gate_list:
        circuit.barrier()
    for gate in gate_list:
        if gate.target >= n_qubits or any(q >= n_qubits for q in gate.controls):
            raise ValueError("streaming gate references a qubit outside the circuit")
        append_controlled_x(circuit, gate)
    return circuit
