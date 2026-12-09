"""Gate-level Aer streaming for the fixed 48 × 24 D2Q9 dam-break tank."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from . import model
from .phase_tag_streaming import (
    decode_phase_tags,
    encode_phase_tags,
    validate_phase_tagged_step,
)
from .walled import WalledTank

NY, NX = 24, 48
DATA_QUBITS, TOTAL_QUBITS = 18, 19

# From Notebook 07. (target, control mask, control value), relative to q3.
# q0 sign, q1 gas/liquid and q2 family are untouched. q18 is the clean auxiliary.
GATES = (
    (1,13,1), (3,7,2), (1,13,8), (2,11,8), (1,13,8),
    (0,14,12), (2,11,8), (0,14,12), (3,7,5), (1,13,13),
    (0,14,12), (1,13,12), (3,7,6), (1,13,12), (0,14,12),
    (4,2,2), (5,2,2), (6,2,2), (7,2,2), (9,258,2),
    (15,16388,4), (15,16396,0), (15,24580,16388), (15,24588,16384), (1,33777,33521),
    (8,33521,33009), (9,33265,33009), (7,33393,32881), (6,33329,32817), (5,33297,32785),
    (4,33281,32769), (7,33649,33393), (6,33585,33329), (5,33553,33297), (4,33537,33281),
    (15,24588,16384), (15,24580,16388), (15,16396,0), (15,16388,4), (4,2,2),
    (5,2,2), (6,2,2), (7,2,2), (9,258,2), (10,8,8),
    (11,8,8), (12,8,8), (14,8200,8), (15,513,1), (15,515,0),
    (15,769,513), (15,771,512), (3,64516,56324), (13,56324,39940), (14,48132,39940),
    (12,52228,35844), (11,50180,33796), (10,49156,32772), (12,60420,52228), (11,58372,50180),
    (10,57348,49156), (15,771,512), (15,769,513), (15,515,0), (15,513,1),
    (10,8,8), (11,8,8), (12,8,8), (14,8200,8), (0,14,12),
    (1,13,12), (3,7,6), (1,13,12), (0,14,12), (1,13,13),
    (3,7,5), (0,14,12), (2,11,8), (0,14,12), (1,13,8),
    (2,11,8), (1,13,8), (3,7,2), (1,13,1),
)


def build_streaming_circuit():
    """Build the controlled-X, wall-reflecting register circuit from Notebook 07."""
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(TOTAL_QUBITS, name="tank_wall_stream")
    for target, mask, value in GATES:
        controls = [q + 3 for q in range(16) if (mask >> q) & 1]
        open_controls = [q for q in controls if not (value >> (q - 3)) & 1]
        for q in open_controls:
            circuit.x(q)
        if len(controls) == 1:
            circuit.cx(controls[0], target + 3)
        else:
            circuit.mcx(controls, target + 3)
        for q in open_controls:
            circuit.x(q)
    return circuit


@dataclass(frozen=True)
class AerStep:
    step: int
    circuit_seconds: float
    auxiliary_probability: float


def _checked_statevector(output: np.ndarray, step: int) -> tuple[np.ndarray, float]:
    """Fail closed before decoding an invalid simulator result."""
    if output.shape != (1 << TOTAL_QUBITS,) or not np.isfinite(output).all():
        raise ArithmeticError(f"Aer returned an invalid statevector at step {step}")
    physical, auxiliary = np.split(output, 2)
    aux_probability = float(np.vdot(auxiliary, auxiliary).real)
    if aux_probability > 1e-14:
        raise ArithmeticError(f"Aer auxiliary failed to return to zero at step {step}")
    norm_squared = float(np.vdot(physical, physical).real) + aux_probability
    if not np.isfinite(norm_squared) or abs(norm_squared - 1.0) > 1e-12:
        raise ArithmeticError(f"Aer returned a non-unit statevector at step {step}")
    return physical, aux_probability


class AerWallStreamer:
    """Execute one gate circuit per post-collision state, with no fallback."""

    def __init__(self, *, threads: int = 2):
        from qiskit_aer import AerSimulator

        if threads < 1:
            raise ValueError("Aer threads must be positive")
        # No fusion: execute the explicit gate sequence, not a fused operator.
        self.backend = AerSimulator(
            method="statevector", device="CPU", precision="double",
            max_parallel_threads=threads, fusion_enable=False,
        )
        self.circuit = build_streaming_circuit()
        self.steps: list[AerStep] = []

    def advance(self, tank: WalledTank, state: model.LBMState) -> model.LBMState:
        from qiskit import QuantumCircuit

        if state.flow.shape != (NY, NX, 9):
            raise ValueError("the Aer wall circuit is defined for the 48 × 24 tank only")
        post = tank._interior(model.collide(
            tank._mirrored_state(state), tank.params, body_acceleration=tank.acceleration,
        ))
        amplitudes, scale = encode_phase_tags(post)
        input_state = np.zeros(1 << TOTAL_QUBITS, dtype=np.complex128)
        input_state[:1 << DATA_QUBITS] = amplitudes.ravel()

        circuit = QuantumCircuit(TOTAL_QUBITS)
        circuit.set_statevector(input_state)
        circuit.compose(self.circuit, inplace=True)
        circuit.save_statevector()
        start = perf_counter()
        result = self.backend.run(circuit, shots=1).result()
        elapsed = perf_counter() - start
        if not result.success:
            raise RuntimeError(f"Aer failed at streaming step {state.step + 1}: {result.status}")
        output = np.asarray(result.get_statevector(0))
        physical, aux_probability = _checked_statevector(output, state.step + 1)
        moved = physical.reshape(amplitudes.shape)
        out, gas, liquid = decode_phase_tags(post, moved, scale)
        validate_phase_tagged_step(state, out, gas, liquid)
        self.steps.append(AerStep(out.step, elapsed, aux_probability))
        return out
