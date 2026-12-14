"""Finite-shot, gate-prepared feedback for the fixed 48 x 24 wall circuit."""
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UCRYGate

from . import model
from .aer_wall_streaming import DATA_QUBITS, TOTAL_QUBITS, NX, NY, build_streaming_circuit
from .phase_tag_streaming import _register_layout, encode_phase_tags, validate_phase_tagged_step


def preparation_angles(amplitudes):
    """For each high-bit prefix, split its mass between the next bit's children."""
    mass = amplitudes.ravel() ** 2
    if mass.size != 1 << DATA_QUBITS or not np.isclose(mass.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("Expected normalized, padded 18-qubit input")
    layers = []
    for _ in range(DATA_QUBITS):
        zero, one = mass[::2], mass[1::2]
        layers.append(2 * np.arctan2(np.sqrt(one), np.sqrt(zero)))
        mass = zero + one
    return layers[::-1]


def measured_circuit(layers, stream):
    """Prepare q17 down to q0. q18 starts clean. Measure all bits in place."""
    circuit = QuantumCircuit(TOTAL_QUBITS)
    for depth, angles in enumerate(layers):
        target = DATA_QUBITS - depth - 1
        if depth == 0:
            circuit.ry(float(angles[0]), target)
        else:
            circuit.append(UCRYGate(angles.tolist()), list(range(target, DATA_QUBITS)))
    circuit.compose(stream, inplace=True)
    circuit.measure_all()
    return circuit


def compile_stream(stream):
    """Compile the Qiskit X/CX/MCX gates once on all padded addresses."""
    addresses = np.arange(1 << (DATA_QUBITS - 3))
    for instruction in stream.data:
        gate = instruction.operation
        bits = [stream.find_bit(q).index - 3 for q in instruction.qubits]
        if min(bits) < 0 or gate.name not in {"x", "cx", "ccx", "mcx"}:
            raise ValueError(f"Unsupported streaming gate {gate.name}")
        mask = sum(1 << bit for bit in bits[:-1])
        addresses[(addresses & mask) == mask] ^= 1 << bits[-1]
    _, valid = _register_layout(NY, NX)
    if not np.array_equal(np.sort(addresses[valid]), valid):
        raise ArithmeticError("Invalid address, auxiliary leakage or non-bijective stream")
    return addresses


def sample_counts(circuit, destinations, shots, rng):
    """Exact ideal shot distribution for this preparation tree and permutation.

    Each rotation targets a fresh zero bit. Distinct prefixes never interfere.
    Binomial splitting batches independent shots without simulating each copy.
    """
    counts = np.array([shots], dtype=np.int64)
    for depth in range(DATA_QUBITS):
        operation = circuit.data[depth].operation
        angles = np.asarray(operation.params)
        if angles.shape != counts.shape or operation.name != ("ry" if depth == 0 else "ucry"):
            raise ValueError("Invalid conditional rotation tree")
        probability = np.sin(angles * 0.5) ** 2
        ones = rng.binomial(counts, probability)
        counts = np.column_stack((counts - ones, ones)).ravel()
    counts = counts.reshape(-1, 8)
    active = np.flatnonzero(counts.any(axis=1))
    measured = np.zeros_like(counts)
    measured[destinations[active]] = counts[active]
    return measured.ravel()


@dataclass(frozen=True)
class Readout:
    step: int
    shots: int
    raw_phase_drift: float
    raw_flow_drift: float
    raw_max_complement_error: float
    corrected_phase_drift: float


def reconstruct(counts, scale, previous, shots):
    """Reconstruct signed populations, then impose known global invariants."""
    _, valid = _register_layout(NY, NX)
    if counts.shape != (1 << DATA_QUBITS,) or counts.dtype.kind not in "iu" or np.any(counts < 0):
        raise ValueError("Invalid count array")
    bins = counts.reshape(-1, 4, 2)[valid]
    if counts.sum() != shots or bins.sum() != shots or bins[:, 1].any():
        raise ArithmeticError("Missing or forbidden measurement outcomes")
    signed = (bins[..., 0].astype(float) - bins[..., 1]) * (scale / shots)
    flow, gas, liquid = signed[:, [0, 2, 3]].T.reshape(3, NY, NX, 9)
    phase = liquid - gas
    phase_error = float(phase.sum() - previous.phase.sum())
    flow_error = float(flow.sum() - previous.flow.sum())
    complement = float(np.max(np.abs((gas + liquid).sum(axis=-1) - 1)))
    # Uniform spatial offsets distributed with the D2Q9 weights add no momentum.
    phase -= (phase_error / (NX * NY)) * model.W
    flow -= (flow_error / (NX * NY)) * model.W
    out = model.LBMState(flow, phase, previous.step + 1)
    validate_phase_tagged_step(previous, out, (model.W - phase)/2, (model.W + phase)/2)
    if not np.isfinite(flow).all() or abs(flow.sum() - previous.flow.sum()) > 1e-9:
        raise ArithmeticError("Invalid flow reconstruction")
    return out, Readout(out.step, shots, phase_error, flow_error, complement,
                        float(phase.sum() - previous.phase.sum()))


def unpack_counts(histogram, shots):
    """Read Qiskit get_counts() strings with q18 at the left and q0 at the right."""
    counts = np.zeros(1 << DATA_QUBITS, dtype=np.int64)
    for bits, number in histogram.items():
        if len(bits) != TOTAL_QUBITS or set(bits) - {"0", "1"}:
            raise ValueError("Expected one 19-bit measurement register")
        if bits[0] != "0":
            raise ArithmeticError("Nonzero auxiliary measurement")
        if not isinstance(number, (int, np.integer)) or not 0 <= number <= shots:
            raise ValueError("Invalid frequency")
        counts[int(bits, 2)] = number
    if sum(map(int, histogram.values())) != shots:
        raise ArithmeticError("Shot total mismatch")
    return counts


class MeasuredStreamer:
    """CPU simulation of the measured Qiskit circuit with classical feedback."""

    def __init__(self, shots, seed, *, count_provider=None):
        if not 1 <= shots <= 2**52:
            raise ValueError("shots must be between 1 and 2**52")
        self.shots = shots
        self.count_provider = count_provider
        self.rng = np.random.default_rng(seed)
        self.stream = build_streaming_circuit()
        self.destinations = compile_stream(self.stream)
        self.steps = []

    def advance(self, tank, state):
        post = tank._interior(model.collide(
            tank._mirrored_state(state), tank.params, body_acceleration=tank.acceleration,
        ))
        amplitudes, scale = encode_phase_tags(post)
        circuit = measured_circuit(preparation_angles(amplitudes), self.stream)
        if self.count_provider is None:
            counts = sample_counts(circuit, self.destinations, self.shots, self.rng)
        else:
            histogram = self.count_provider(circuit, self.shots)
            counts = unpack_counts(histogram, self.shots)
        out, record = reconstruct(counts, scale, post, self.shots)
        self.steps.append(record)
        return out
