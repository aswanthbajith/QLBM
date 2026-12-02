"""Logical periodic streaming for signed two-distribution D2Q9 populations.

This module describes and simulates a 10-qubit basis permutation and an ideal
logical hybrid timestep. It does not build a Qiskit circuit, synthesize state
preparation, or submit a QPU job. Each population magnitude is encoded as a
probability and its sign is stored in one label bit; the distribution selector
distinguishes flow from phase.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

import two_phase_lbm as lbm


N_QUBITS = 10
STATE_DIMENSION = 1 << N_QUBITS
SIGN_QUBIT = 0
DISTRIBUTION_QUBIT = 1
X_DIRECTION_QUBITS = (2, 3)
Y_DIRECTION_QUBITS = (4, 5)
X_POSITION_QUBITS = (6, 7)
Y_POSITION_QUBITS = (8, 9)

# The classical solver's D2Q9 order, expressed as (cx, cy).
VELOCITIES = (
    (0, 0),
    (-1, 0),
    (0, -1),
    (1, 0),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
)


@dataclass(frozen=True)
class ControlledX:
    """An X operation with explicit positive or negative controls."""

    target: int
    controls: tuple[int, ...]
    values: tuple[int, ...]


def _axis_code(component: int) -> int:
    """Encode a periodic component: stay=0, negative=1, positive=2."""
    return {0: 0, -1: 1, 1: 2}[component]


DIRECTION_CODES = tuple(
    _axis_code(cx) | (_axis_code(cy) << 2) for cx, cy in VELOCITIES
)


def label_index(
    y: int,
    x: int,
    direction: int,
    distribution: int,
    sign: int,
) -> int:
    """Map a valid 4x4 D2Q9 population label into the 10-qubit index."""
    if not (0 <= y < 4 and 0 <= x < 4):
        raise ValueError("the logical streaming register supports a 4x4 grid")
    if not 0 <= direction < 9 or distribution not in (0, 1) or sign not in (0, 1):
        raise ValueError("direction, distribution, or sign label is outside its valid domain")
    direction_code = DIRECTION_CODES[direction]
    return (
        sign
        | (distribution << 1)
        | (direction_code << 2)
        | (x << 6)
        | (y << 8)
    )


def encode_signed_populations(
    flow: np.ndarray,
    phase: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Prepare ideal basis amplitudes sqrt(|population| / L1_norm).

    ``flow`` and ``phase`` are classical input arrays with shape ``(4,4,9)``.
    This function prepares a NumPy state vector as a simulation aid; it is not
    a quantum state-preparation circuit.
    """
    populations = (np.asarray(flow, dtype=np.float64), np.asarray(phase, dtype=np.float64))
    if any(values.shape != (4, 4, 9) for values in populations):
        raise ValueError("flow and phase must both have shape (4, 4, 9)")
    if any(not np.isfinite(values).all() for values in populations):
        raise ValueError("populations must be finite")
    normalization = float(sum(np.sum(np.abs(values)) for values in populations))
    if normalization <= 0.0:
        raise ValueError("at least one population must be nonzero")

    amplitudes = np.zeros(STATE_DIMENSION, dtype=np.complex128)
    for distribution, values in enumerate(populations):
        for y in range(4):
            for x in range(4):
                for direction in range(9):
                    value = float(values[y, x, direction])
                    if value == 0.0:
                        continue
                    sign = int(value < 0.0)
                    index = label_index(y, x, direction, distribution, sign)
                    amplitudes[index] = np.sqrt(abs(value) / normalization)
    norm_error = abs(float(np.vdot(amplitudes, amplitudes).real) - 1.0)
    if norm_error > 2e-15:
        raise ArithmeticError(f"signed population encoding failed normalization: {norm_error:.3e}")
    return amplitudes, normalization


def decode_signed_probabilities(probabilities: np.ndarray, normalization: float) -> tuple[np.ndarray, np.ndarray]:
    """Decode ideal or sampled basis probabilities back to signed populations."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (STATE_DIMENSION,) or not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be a finite vector with length 1024")
    if np.min(probabilities) < -1e-14 or normalization <= 0.0 or not np.isfinite(normalization):
        raise ValueError("probabilities must be nonnegative and normalization positive")
    probabilities = np.maximum(probabilities, 0.0)
    decoded = [np.zeros((4, 4, 9), dtype=np.float64) for _ in range(2)]
    for distribution in range(2):
        for y in range(4):
            for x in range(4):
                for direction in range(9):
                    positive = probabilities[
                        label_index(y, x, direction, distribution, 0)
                    ]
                    negative = probabilities[
                        label_index(y, x, direction, distribution, 1)
                    ]
                    decoded[distribution][y, x, direction] = normalization * (
                        positive - negative
                    )
    return decoded[0], decoded[1]


def _controls_for_code(qubits: tuple[int, int], code: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return qubits, (code & 1, (code >> 1) & 1)


def periodic_streaming_gates() -> tuple[ControlledX, ...]:
    """Return an 8-MCX periodic streaming circuit for 4x4 signed D2Q9 labels.

    The direction register stores independent two-bit x/y component codes.
    Code 0 stays, 1 shifts by -1, 2 shifts by +1, and 3 is unused. On unused
    codes, component 3 is extended as a zero shift; this gives a reversible
    unitary permutation while leaving all valid D2Q9 labels unchanged.
    """
    gates: list[ControlledX] = []

    # x direction -1: decrement x modulo four. Toggle the high bit using the
    # old low bit before toggling the low bit.
    controls, values = _controls_for_code(X_DIRECTION_QUBITS, 1)
    gates.append(ControlledX(X_POSITION_QUBITS[1], controls + (X_POSITION_QUBITS[0],), values + (0,)))
    gates.append(ControlledX(X_POSITION_QUBITS[0], controls, values))

    # x direction +1: increment x modulo four.
    controls, values = _controls_for_code(X_DIRECTION_QUBITS, 2)
    gates.append(ControlledX(X_POSITION_QUBITS[1], controls + (X_POSITION_QUBITS[0],), values + (1,)))
    gates.append(ControlledX(X_POSITION_QUBITS[0], controls, values))

    # The same two-bit modular arithmetic applies to y.
    controls, values = _controls_for_code(Y_DIRECTION_QUBITS, 1)
    gates.append(ControlledX(Y_POSITION_QUBITS[1], controls + (Y_POSITION_QUBITS[0],), values + (0,)))
    gates.append(ControlledX(Y_POSITION_QUBITS[0], controls, values))
    controls, values = _controls_for_code(Y_DIRECTION_QUBITS, 2)
    gates.append(ControlledX(Y_POSITION_QUBITS[1], controls + (Y_POSITION_QUBITS[0],), values + (1,)))
    gates.append(ControlledX(Y_POSITION_QUBITS[0], controls, values))
    return tuple(gates)


def direct_direction_code_gates() -> tuple[ControlledX, ...]:
    """Return a conventional exact-code baseline with one predicate per D2Q9 direction.

    The four direction bits directly store the solver direction index 0..8.
    Each moving component uses an exact four-bit direction control, plus the
    old low position bit for the high-bit toggle in a modulo-four shift.
    Invalid codes 9..15 are identity. This is a logical baseline, not a
    hardware-synthesized circuit.
    """
    gates: list[ControlledX] = []
    direction_qubits = (2, 3, 4, 5)
    for direction, (cx, cy) in enumerate(VELOCITIES):
        controls = direction_qubits
        values = tuple((direction >> bit) & 1 for bit in range(4))
        for component, position_qubits in (
            (cx, X_POSITION_QUBITS),
            (cy, Y_POSITION_QUBITS),
        ):
            if component == 0:
                continue
            decrement = component < 0
            old_low_value = 0 if decrement else 1
            gates.append(
                ControlledX(
                    position_qubits[1],
                    controls + (position_qubits[0],),
                    values + (old_low_value,),
                )
            )
            gates.append(ControlledX(position_qubits[0], controls, values))
    return tuple(gates)


def _apply_gate_to_index(index: int, gate: ControlledX) -> int:
    if any(((index >> control) & 1) != value for control, value in zip(gate.controls, gate.values, strict=True)):
        return index
    return index ^ (1 << gate.target)


def logical_basis_destination(index: int) -> int:
    """Independent coordinate reference for all valid and padded labels."""
    if not 0 <= index < STATE_DIMENSION:
        raise ValueError("basis index is outside the 10-qubit register")
    sign = index & 1
    distribution = (index >> 1) & 1
    direction_code = (index >> 2) & 0xF
    x_code = direction_code & 0x3
    y_code = (direction_code >> 2) & 0x3
    x = (index >> 6) & 0x3
    y = (index >> 8) & 0x3
    dx = (0, -1, 1, 0)[x_code]
    dy = (0, -1, 1, 0)[y_code]
    x_target = (x + dx) % 4
    y_target = (y + dy) % 4
    return sign | (distribution << 1) | (direction_code << 2) | (x_target << 6) | (y_target << 8)


def direct_code_basis_destination(index: int) -> int:
    """Coordinate reference for the conventional direction-index baseline."""
    if not 0 <= index < STATE_DIMENSION:
        raise ValueError("basis index is outside the 10-qubit register")
    sign = index & 1
    distribution = (index >> 1) & 1
    direction = (index >> 2) & 0xF
    x = (index >> 6) & 0x3
    y = (index >> 8) & 0x3
    dx, dy = VELOCITIES[direction] if direction < len(VELOCITIES) else (0, 0)
    x_target = (x + dx) % 4
    y_target = (y + dy) % 4
    return sign | (distribution << 1) | (direction << 2) | (x_target << 6) | (y_target << 8)


def apply_streaming(amplitudes: np.ndarray, gates: tuple[ControlledX, ...] | None = None) -> np.ndarray:
    """Apply the logical controlled-X gate list to a 10-qubit state vector."""
    source = np.asarray(amplitudes, dtype=np.complex128)
    if source.shape != (STATE_DIMENSION,) or not np.isfinite(source).all():
        raise ValueError("amplitudes must be a finite vector with length 1024")
    result = source.copy()
    indices = np.arange(STATE_DIMENSION)
    for gate in periodic_streaming_gates() if gates is None else gates:
        active = np.ones(STATE_DIMENSION, dtype=bool)
        for control, value in zip(gate.controls, gate.values, strict=True):
            active &= ((indices >> control) & 1) == value
        zero_indices = indices[active & (((indices >> gate.target) & 1) == 0)]
        one_indices = zero_indices | (1 << gate.target)
        lower = result[zero_indices].copy()
        upper = result[one_indices].copy()
        result[zero_indices] = upper
        result[one_indices] = lower
    return result


def classical_stream(flow: np.ndarray, phase: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent coordinate-loop periodic streaming reference."""
    source_fields = (np.asarray(flow, dtype=np.float64), np.asarray(phase, dtype=np.float64))
    if any(field.shape != (4, 4, 9) for field in source_fields):
        raise ValueError("flow and phase must both have shape (4, 4, 9)")
    outputs = [np.zeros((4, 4, 9), dtype=np.float64) for _ in range(2)]
    for distribution, source in enumerate(source_fields):
        for y in range(4):
            for x in range(4):
                for direction, (cx, cy) in enumerate(VELOCITIES):
                    target_x = (x + cx) % 4
                    target_y = (y + cy) % 4
                    outputs[distribution][target_y, target_x, direction] = source[y, x, direction]
    return outputs[0], outputs[1]


def verify_streaming_permutation() -> dict[str, object]:
    """Exhaustively verify all basis labels, inverse, four-step cycle, and superpositions."""
    gates = periodic_streaming_gates()
    baseline_gates = direct_direction_code_gates()
    checked_valid = 0
    destinations: set[int] = set()
    baseline_destinations: set[int] = set()
    max_superposition_error = 0.0
    max_baseline_superposition_error = 0.0
    for index in range(STATE_DIMENSION):
        mapped = index
        for gate in gates:
            mapped = _apply_gate_to_index(mapped, gate)
        expected = logical_basis_destination(index)
        if mapped != expected:
            raise AssertionError(f"logical streaming mismatch at basis index {index}")
        if expected in destinations:
            raise AssertionError("logical streaming map is not one-to-one")
        destinations.add(expected)
        if (index >> 2) & 0xF in DIRECTION_CODES:
            checked_valid += 1

        inverse = expected
        for gate in reversed(gates):
            inverse = _apply_gate_to_index(inverse, gate)
        if inverse != index:
            raise AssertionError(f"inverse streaming mismatch at basis index {index}")
        cycle = index
        for _ in range(4):
            for gate in gates:
                cycle = _apply_gate_to_index(cycle, gate)
        if cycle != index:
            raise AssertionError(f"four-step periodic cycle failed at basis index {index}")

        baseline_mapped = index
        for gate in baseline_gates:
            baseline_mapped = _apply_gate_to_index(baseline_mapped, gate)
        baseline_expected = direct_code_basis_destination(index)
        if baseline_mapped != baseline_expected:
            raise AssertionError(f"direct-code baseline mismatch at basis index {index}")
        if baseline_expected in baseline_destinations:
            raise AssertionError("direct-code baseline is not one-to-one")
        baseline_destinations.add(baseline_expected)
        baseline_inverse = baseline_expected
        for gate in reversed(baseline_gates):
            baseline_inverse = _apply_gate_to_index(baseline_inverse, gate)
        if baseline_inverse != index:
            raise AssertionError(f"direct-code inverse mismatch at basis index {index}")
        baseline_cycle = index
        for _ in range(4):
            for gate in baseline_gates:
                baseline_cycle = _apply_gate_to_index(baseline_cycle, gate)
        if baseline_cycle != index:
            raise AssertionError(f"direct-code four-step cycle failed at basis index {index}")

    rng = np.random.default_rng(20261202)
    source = rng.normal(size=STATE_DIMENSION) + 1j * rng.normal(size=STATE_DIMENSION)
    source /= np.linalg.norm(source)
    expected_state = np.zeros_like(source)
    for index, amplitude in enumerate(source):
        expected_state[logical_basis_destination(index)] = amplitude
    actual_state = apply_streaming(source, gates)
    max_superposition_error = float(np.max(np.abs(actual_state - expected_state)))
    np.testing.assert_allclose(actual_state, expected_state, rtol=0.0, atol=1e-15)
    baseline_expected_state = np.zeros_like(source)
    for index, amplitude in enumerate(source):
        baseline_expected_state[direct_code_basis_destination(index)] = amplitude
    baseline_actual_state = apply_streaming(source, baseline_gates)
    max_baseline_superposition_error = float(
        np.max(np.abs(baseline_actual_state - baseline_expected_state))
    )
    np.testing.assert_allclose(
        baseline_actual_state, baseline_expected_state, rtol=0.0, atol=1e-15
    )

    for distribution in range(2):
        for sign in range(2):
            for direction, direction_code in enumerate(DIRECTION_CODES):
                for y in range(4):
                    for x in range(4):
                        optimized_source = label_index(y, x, direction, distribution, sign)
                        baseline_source = sign | (distribution << 1) | (direction << 2) | (x << 6) | (y << 8)
                        optimized_target = logical_basis_destination(optimized_source)
                        baseline_target = direct_code_basis_destination(baseline_source)
                        optimized_coordinates = ((optimized_target >> 8) & 3, (optimized_target >> 6) & 3)
                        baseline_coordinates = ((baseline_target >> 8) & 3, (baseline_target >> 6) & 3)
                        if optimized_coordinates != baseline_coordinates:
                            raise AssertionError("optimized and direct-code maps disagree on a valid population")

    optimized_count = len(gates)
    baseline_count = len(baseline_gates)

    return {
        "qubits": N_QUBITS,
        "basis_states_checked": STATE_DIMENSION,
        "valid_population_label_states": 4 * 4 * 9 * 2 * 2,
        "padded_direction_label_states": STATE_DIMENSION - 4 * 4 * 9 * 2 * 2,
        "valid_population_basis_labels_checked": checked_valid,
        "all_basis_destinations_unique": len(destinations) == STATE_DIMENSION,
        "inverse_checked_on_all_basis_states": True,
        "four_step_periodic_return_checked_on_all_basis_states": True,
        "complex_superposition_max_amplitude_error": max_superposition_error,
        "baseline_complex_superposition_max_amplitude_error": max_baseline_superposition_error,
        "logical_controlled_x_count": optimized_count,
        "logical_control_counts": [len(gate.controls) for gate in gates],
        "max_logical_controls": max(len(gate.controls) for gate in gates),
        "direct_direction_code_baseline": {
            "controlled_x_count": baseline_count,
            "control_counts": [len(gate.controls) for gate in baseline_gates],
            "max_controls": max(len(gate.controls) for gate in baseline_gates),
            "basis_states_checked": len(baseline_destinations),
            "inverse_checked_on_all_basis_states": True,
            "four_step_periodic_return_checked_on_all_basis_states": True,
        },
        "logical_controlled_x_reduction_fraction_vs_direct_code": (
            1.0 - optimized_count / baseline_count
        ),
        "work_ancillas": 0,
        "qiskit_transpilation_or_hardware_target_used": False,
    }


def validate_population_streaming(
    flow: np.ndarray,
    phase: np.ndarray,
    shots: int = 8192,
    seed: int = 20261202,
) -> dict[str, object]:
    """Compare ideal encoded streaming with independent populations and counts."""
    if shots <= 0:
        raise ValueError("shots must be positive")
    source_state, normalization = encode_signed_populations(flow, phase)
    streamed_state = apply_streaming(source_state)
    decoded_flow, decoded_phase = decode_signed_probabilities(
        np.abs(streamed_state) ** 2, normalization
    )
    reference_flow, reference_phase = classical_stream(flow, phase)
    exact_error = max(
        float(np.max(np.abs(decoded_flow - reference_flow))),
        float(np.max(np.abs(decoded_phase - reference_phase))),
    )
    np.testing.assert_allclose(decoded_flow, reference_flow, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(decoded_phase, reference_phase, rtol=2e-14, atol=2e-14)

    probabilities = np.abs(streamed_state) ** 2
    counts = np.random.default_rng(seed).multinomial(shots, probabilities)
    sampled_flow, sampled_phase = decode_signed_probabilities(counts / shots, normalization)
    sampled_errors = {
        "flow_max_abs": float(np.max(np.abs(sampled_flow - reference_flow))),
        "phase_max_abs": float(np.max(np.abs(sampled_phase - reference_phase))),
        "flow_rms_abs": float(np.sqrt(np.mean((sampled_flow - reference_flow) ** 2))),
        "phase_rms_abs": float(np.sqrt(np.mean((sampled_phase - reference_phase) ** 2))),
    }
    return {
        "execution": "logical NumPy statevector permutation plus ideal multinomial count sample; no Qiskit, noise model, backend, or QPU",
        "normalization_l1": normalization,
        "shots": shots,
        "seed": seed,
        "source_probability_normalization_error": abs(float(np.sum(np.abs(source_state) ** 2)) - 1.0),
        "exact_decoded_vs_classical_max_abs_error": exact_error,
        "sampled_population_errors": sampled_errors,
        "sampled_count_total": int(np.sum(counts)),
        "sampled_counts": counts.tolist(),
        "nonzero_population_values": int(np.count_nonzero(flow) + np.count_nonzero(phase)),
        "nonzero_signed_label_support": int(np.count_nonzero(source_state)),
    }


def logical_hybrid_step_exact(
    state: lbm.LBMState,
    params: lbm.LBMParameters = lbm.LBMParameters(),
) -> tuple[lbm.LBMState, lbm.LBMDiagnostics]:
    """Run classical collision plus exact logical streaming and probability decode.

    This validates hybrid-step orchestration with an ideal NumPy statevector.
    State preparation is direct amplitude loading, probabilities are decoded
    exactly, and collision/force evaluation remains classical. It is not an
    executable Qiskit or finite-shot/QPU timestep.
    """
    collided, phi_before, density_before, velocity_before = lbm._collide_state(state, params)
    amplitudes, normalization = encode_signed_populations(collided.flow, collided.phase)
    streamed = apply_streaming(amplitudes)
    flow, phase = decode_signed_probabilities(np.abs(streamed) ** 2, normalization)
    result = lbm.LBMState(flow=flow, phase=phase, step=state.step + 1)
    projection = lbm.PhaseBoundsProjectionDiagnostics()
    if params.phase_bounds_policy == "mass_conservative_l2":
        raw_phi = np.sum(result.phase, axis=-1)
        result, projection = lbm.project_state_phase_mass_conservatively(
            result, float(np.sum(phi_before))
        )
        if projection.applied:
            projection = replace(
                projection,
                free_energy_change=lbm.phase_free_energy(
                    np.sum(result.phase, axis=-1), params
                )
                - lbm.phase_free_energy(raw_phi, params),
            )
    diagnostics = lbm._step_diagnostics(
        phi_before, density_before, velocity_before, result, params, projection
    )
    return result, diagnostics
