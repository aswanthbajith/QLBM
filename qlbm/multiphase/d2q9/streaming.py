"""Logical periodic streaming for signed two-distribution D2Q9 populations.

Power-of-two periodic grids use factorized x/y direction codes and one sign
label. The default 4x4 layout remains the basis for the existing Qiskit
compilation and sampling artifacts. The generalized NumPy logical path does
not itself compile a circuit, synthesize state preparation, or submit a QPU
job.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import solver as lbm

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


DIRECTION_CODES = tuple(_axis_code(cx) | (_axis_code(cy) << 2) for cx, cy in VELOCITIES)


@dataclass(frozen=True)
class GridLayout:
    """Bit layout for a power-of-two ``(ny, nx)`` periodic D2Q9 grid."""

    nx: int = 4
    ny: int = 4

    def __post_init__(self) -> None:
        """Validate and normalize the power-of-two grid dimensions."""
        for name, size in (("nx", self.nx), ("ny", self.ny)):
            if (
                isinstance(size, (bool, np.bool_))
                or not isinstance(size, (int, np.integer))
                or size < 2
                or int(size) & (int(size) - 1)
            ):
                raise ValueError(f"{name} must be a power of two of at least two cells")
            object.__setattr__(self, name, int(size))

    @property
    def x_bits(self) -> int:
        """Number of position qubits required for the x dimension."""
        return self.nx.bit_length() - 1

    @property
    def y_bits(self) -> int:
        """Number of position qubits required for the y dimension."""
        return self.ny.bit_length() - 1

    @property
    def x_position_qubits(self) -> tuple[int, ...]:
        """Qubit indices encoding the x coordinate."""
        return tuple(range(6, 6 + self.x_bits))

    @property
    def y_position_qubits(self) -> tuple[int, ...]:
        """Qubit indices encoding the y coordinate."""
        return tuple(range(6 + self.x_bits, 6 + self.x_bits + self.y_bits))

    @property
    def n_qubits(self) -> int:
        """Total qubit count for the signed two-distribution label layout."""
        return 6 + self.x_bits + self.y_bits

    @property
    def state_dimension(self) -> int:
        """Hilbert-space dimension of the label register."""
        return 1 << self.n_qubits

    @property
    def shape(self) -> tuple[int, int]:
        """Return the grid shape in array order, ``(ny, nx)``."""
        return self.ny, self.nx

    def label_index(
        self,
        y: int,
        x: int,
        direction: int,
        distribution: int,
        sign: int,
    ) -> int:
        """Encode a valid cell, direction, distribution, and sign as an index."""
        if not (0 <= y < self.ny and 0 <= x < self.nx):
            raise ValueError("cell coordinate is outside the grid layout")
        if not 0 <= direction < 9 or distribution not in (0, 1) or sign not in (0, 1):
            raise ValueError(
                "direction, distribution, or sign label is outside its valid domain"
            )
        direction_code = DIRECTION_CODES[direction]
        return (
            sign
            | (distribution << 1)
            | (direction_code << 2)
            | (x << 6)
            | (y << (6 + self.x_bits))
        )


DEFAULT_LAYOUT = GridLayout()
N_QUBITS = DEFAULT_LAYOUT.n_qubits
STATE_DIMENSION = DEFAULT_LAYOUT.state_dimension


def layout_for_shape(shape: tuple[int, int]) -> GridLayout:
    """Return the bit layout for an ``(ny, nx)`` power-of-two grid shape."""
    if len(shape) != 2:
        raise ValueError("grid shape must be a two-element (ny, nx) pair")
    return GridLayout(nx=shape[1], ny=shape[0])


def label_index(
    y: int,
    x: int,
    direction: int,
    distribution: int,
    sign: int,
    layout: GridLayout = DEFAULT_LAYOUT,
) -> int:
    """Map a valid signed population label into the selected qubit layout."""
    return layout.label_index(y, x, direction, distribution, sign)


def encode_signed_populations(
    flow: np.ndarray,
    phase: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Prepare ideal basis amplitudes sqrt(|population| / L1_norm).

    ``flow`` and ``phase`` have shape ``(ny,nx,9)`` for power-of-two ``ny``
    and ``nx``. This function prepares a NumPy state vector as a simulation
    aid; it is not a quantum state-preparation circuit.
    """
    populations = (
        np.asarray(flow, dtype=np.float64),
        np.asarray(phase, dtype=np.float64),
    )
    if any(values.ndim != 3 or values.shape[-1] != 9 for values in populations):
        raise ValueError("flow and phase must both have shape (ny, nx, 9)")
    if populations[0].shape != populations[1].shape:
        raise ValueError("flow and phase shapes must match")
    layout = layout_for_shape(populations[0].shape[:2])
    if any(not np.isfinite(values).all() for values in populations):
        raise ValueError("populations must be finite")
    normalization = float(sum(np.sum(np.abs(values)) for values in populations))
    if normalization <= 0.0:
        raise ValueError("at least one population must be nonzero")

    amplitudes = np.zeros(layout.state_dimension, dtype=np.complex128)
    for distribution, values in enumerate(populations):
        for y in range(layout.ny):
            for x in range(layout.nx):
                for direction in range(9):
                    value = float(values[y, x, direction])
                    if value == 0.0:
                        continue
                    sign = int(value < 0.0)
                    index = label_index(y, x, direction, distribution, sign, layout)
                    amplitudes[index] = np.sqrt(abs(value) / normalization)
    norm_error = abs(float(np.vdot(amplitudes, amplitudes).real) - 1.0)
    if norm_error > 2e-15:
        raise ArithmeticError(
            f"signed population encoding failed normalization: {norm_error:.3e}"
        )
    return amplitudes, normalization


def decode_signed_probabilities(
    probabilities: np.ndarray,
    normalization: float,
    grid_shape: tuple[int, int] = (4, 4),
) -> tuple[np.ndarray, np.ndarray]:
    """Decode ideal or sampled basis probabilities back to signed populations."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    layout = layout_for_shape(grid_shape)
    if (
        probabilities.shape != (layout.state_dimension,)
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError(
            f"probabilities must be a finite vector with length {layout.state_dimension}"
        )
    if (
        np.min(probabilities) < -1e-14
        or normalization <= 0.0
        or not np.isfinite(normalization)
    ):
        raise ValueError("probabilities must be nonnegative and normalization positive")
    probabilities = np.maximum(probabilities, 0.0)
    decoded = [np.zeros((layout.ny, layout.nx, 9), dtype=np.float64) for _ in range(2)]
    for distribution in range(2):
        for y in range(layout.ny):
            for x in range(layout.nx):
                for direction in range(9):
                    positive = probabilities[
                        label_index(y, x, direction, distribution, 0, layout)
                    ]
                    negative = probabilities[
                        label_index(y, x, direction, distribution, 1, layout)
                    ]
                    decoded[distribution][y, x, direction] = normalization * (
                        positive - negative
                    )
    return decoded[0], decoded[1]


def _append_conditional_unit_shift(
    gates: list[ControlledX],
    position_qubits: tuple[int, ...],
    controls: tuple[int, ...],
    values: tuple[int, ...],
    *,
    increment: bool,
) -> None:
    """Append a ripple-controlled increment/decrement modulo the grid width."""
    carry_value = 1 if increment else 0
    for bit in range(len(position_qubits) - 1, 0, -1):
        lower = position_qubits[:bit]
        gates.append(
            ControlledX(
                position_qubits[bit],
                controls + lower,
                values + (carry_value,) * len(lower),
            )
        )
    gates.append(ControlledX(position_qubits[0], controls, values))


def periodic_streaming_gates(
    layout: GridLayout = DEFAULT_LAYOUT,
) -> tuple[ControlledX, ...]:
    """Return the exact factorized periodic D2Q9 stream for the selected grid.

    The direction register stores independent two-bit x/y component codes.
    Code 0 stays, 1 shifts by -1, 2 shifts by +1, and 3 is unused. On unused
    codes, component 3 is extended as a zero shift; this gives a reversible
    unitary permutation while leaving all valid D2Q9 labels unchanged.
    """
    gates: list[ControlledX] = []
    for position_qubits, direction_qubits in (
        (layout.x_position_qubits, X_DIRECTION_QUBITS),
        (layout.y_position_qubits, Y_DIRECTION_QUBITS),
    ):
        for component_code in (1, 2):
            values = (component_code & 1, (component_code >> 1) & 1)
            _append_conditional_unit_shift(
                gates,
                position_qubits,
                direction_qubits,
                values,
                increment=component_code == 2,
            )
    return tuple(gates)


def direct_direction_code_gates(
    layout: GridLayout = DEFAULT_LAYOUT,
) -> tuple[ControlledX, ...]:
    """Return a conventional exact-code baseline with one predicate per D2Q9 direction.

    The four direction bits directly store the solver direction index 0..8.
    Each moving component uses an exact four-bit direction control and a
    ripple-controlled modular position shift.
    Invalid codes 9..15 are identity. This is a logical baseline, not a
    hardware-synthesized circuit.
    """
    gates: list[ControlledX] = []
    direction_qubits = (2, 3, 4, 5)
    for direction, (cx, cy) in enumerate(VELOCITIES):
        controls = direction_qubits
        values = tuple((direction >> bit) & 1 for bit in range(4))
        for component, position_qubits in (
            (cx, layout.x_position_qubits),
            (cy, layout.y_position_qubits),
        ):
            if component == 0:
                continue
            _append_conditional_unit_shift(
                gates,
                position_qubits,
                controls,
                values,
                increment=component > 0,
            )
    return tuple(gates)


def _apply_gate_to_index(index: int, gate: ControlledX) -> int:
    if any(
        ((index >> control) & 1) != value
        for control, value in zip(gate.controls, gate.values, strict=True)
    ):
        return index
    return index ^ (1 << gate.target)


def logical_basis_destination(
    index: int,
    layout: GridLayout = DEFAULT_LAYOUT,
) -> int:
    """Independent coordinate reference for all valid and padded labels."""
    if not 0 <= index < layout.state_dimension:
        raise ValueError("basis index is outside the selected register")
    sign = index & 1
    distribution = (index >> 1) & 1
    direction_code = (index >> 2) & 0xF
    x_code = direction_code & 0x3
    y_code = (direction_code >> 2) & 0x3
    x = (index >> 6) & (layout.nx - 1)
    y = (index >> (6 + layout.x_bits)) & (layout.ny - 1)
    dx = (0, -1, 1, 0)[x_code]
    dy = (0, -1, 1, 0)[y_code]
    x_target = (x + dx) % layout.nx
    y_target = (y + dy) % layout.ny
    return (
        sign
        | (distribution << 1)
        | (direction_code << 2)
        | (x_target << 6)
        | (y_target << (6 + layout.x_bits))
    )


def direct_code_basis_destination(
    index: int,
    layout: GridLayout = DEFAULT_LAYOUT,
) -> int:
    """Coordinate reference for the conventional direction-index baseline."""
    if not 0 <= index < layout.state_dimension:
        raise ValueError("basis index is outside the selected register")
    sign = index & 1
    distribution = (index >> 1) & 1
    direction = (index >> 2) & 0xF
    x = (index >> 6) & (layout.nx - 1)
    y = (index >> (6 + layout.x_bits)) & (layout.ny - 1)
    dx, dy = VELOCITIES[direction] if direction < len(VELOCITIES) else (0, 0)
    x_target = (x + dx) % layout.nx
    y_target = (y + dy) % layout.ny
    return (
        sign
        | (distribution << 1)
        | (direction << 2)
        | (x_target << 6)
        | (y_target << (6 + layout.x_bits))
    )


def apply_streaming(
    amplitudes: np.ndarray,
    gates: tuple[ControlledX, ...] | None = None,
    layout: GridLayout = DEFAULT_LAYOUT,
) -> np.ndarray:
    """Apply the logical controlled-X gate list to a state vector."""
    source = np.asarray(amplitudes, dtype=np.complex128)
    if source.shape != (layout.state_dimension,) or not np.isfinite(source).all():
        raise ValueError(
            f"amplitudes must be a finite vector with length {layout.state_dimension}"
        )
    result = source.copy()
    indices = np.arange(layout.state_dimension)
    for gate in periodic_streaming_gates(layout) if gates is None else gates:
        active = np.ones(layout.state_dimension, dtype=bool)
        for control, value in zip(gate.controls, gate.values, strict=True):
            active &= ((indices >> control) & 1) == value
        zero_indices = indices[active & (((indices >> gate.target) & 1) == 0)]
        one_indices = zero_indices | (1 << gate.target)
        lower = result[zero_indices].copy()
        upper = result[one_indices].copy()
        result[zero_indices] = upper
        result[one_indices] = lower
    return result


def classical_stream(
    flow: np.ndarray, phase: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Independent coordinate-loop periodic streaming reference."""
    source_fields = (
        np.asarray(flow, dtype=np.float64),
        np.asarray(phase, dtype=np.float64),
    )
    if any(field.ndim != 3 or field.shape[-1] != 9 for field in source_fields):
        raise ValueError("flow and phase must both have shape (ny, nx, 9)")
    if source_fields[0].shape != source_fields[1].shape:
        raise ValueError("flow and phase shapes must match")
    layout = layout_for_shape(source_fields[0].shape[:2])
    outputs = [np.zeros((layout.ny, layout.nx, 9), dtype=np.float64) for _ in range(2)]
    for distribution, source in enumerate(source_fields):
        for y in range(layout.ny):
            for x in range(layout.nx):
                for direction, (cx, cy) in enumerate(VELOCITIES):
                    target_x = (x + cx) % layout.nx
                    target_y = (y + cy) % layout.ny
                    outputs[distribution][target_y, target_x, direction] = source[
                        y, x, direction
                    ]
    return outputs[0], outputs[1]


def verify_streaming_permutation(
    layout: GridLayout = DEFAULT_LAYOUT,
) -> dict[str, Any]:
    """Verify all basis labels, inverse, four-step cycle, and superpositions."""
    return_period = max(layout.nx, layout.ny)
    gates = periodic_streaming_gates(layout)
    baseline_gates = direct_direction_code_gates(layout)
    checked_valid = 0
    destinations: set[int] = set()
    baseline_destinations: set[int] = set()
    max_superposition_error = 0.0
    max_baseline_superposition_error = 0.0
    for index in range(layout.state_dimension):
        mapped = index
        for gate in gates:
            mapped = _apply_gate_to_index(mapped, gate)
        expected = logical_basis_destination(index, layout)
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
        for _ in range(return_period):
            for gate in gates:
                cycle = _apply_gate_to_index(cycle, gate)
        if cycle != index:
            raise AssertionError(
                f"four-step periodic cycle failed at basis index {index}"
            )

        baseline_mapped = index
        for gate in baseline_gates:
            baseline_mapped = _apply_gate_to_index(baseline_mapped, gate)
        baseline_expected = direct_code_basis_destination(index, layout)
        if baseline_mapped != baseline_expected:
            raise AssertionError(
                f"direct-code baseline mismatch at basis index {index}"
            )
        if baseline_expected in baseline_destinations:
            raise AssertionError("direct-code baseline is not one-to-one")
        baseline_destinations.add(baseline_expected)
        baseline_inverse = baseline_expected
        for gate in reversed(baseline_gates):
            baseline_inverse = _apply_gate_to_index(baseline_inverse, gate)
        if baseline_inverse != index:
            raise AssertionError(f"direct-code inverse mismatch at basis index {index}")
        baseline_cycle = index
        for _ in range(return_period):
            for gate in baseline_gates:
                baseline_cycle = _apply_gate_to_index(baseline_cycle, gate)
        if baseline_cycle != index:
            raise AssertionError(
                f"direct-code four-step cycle failed at basis index {index}"
            )

    rng = np.random.default_rng(20261202)
    source = rng.normal(size=layout.state_dimension) + 1j * rng.normal(
        size=layout.state_dimension
    )
    source /= np.linalg.norm(source)
    expected_state = np.zeros_like(source)
    for index, amplitude in enumerate(source):
        expected_state[logical_basis_destination(index, layout)] = amplitude
    actual_state = apply_streaming(source, gates, layout)
    max_superposition_error = float(np.max(np.abs(actual_state - expected_state)))
    np.testing.assert_allclose(actual_state, expected_state, rtol=0.0, atol=1e-15)
    baseline_expected_state = np.zeros_like(source)
    for index, amplitude in enumerate(source):
        baseline_expected_state[direct_code_basis_destination(index, layout)] = (
            amplitude
        )
    baseline_actual_state = apply_streaming(source, baseline_gates, layout)
    max_baseline_superposition_error = float(
        np.max(np.abs(baseline_actual_state - baseline_expected_state))
    )
    np.testing.assert_allclose(
        baseline_actual_state, baseline_expected_state, rtol=0.0, atol=1e-15
    )

    for distribution in range(2):
        for sign in range(2):
            for direction, direction_code in enumerate(DIRECTION_CODES):
                for y in range(layout.ny):
                    for x in range(layout.nx):
                        optimized_source = label_index(
                            y, x, direction, distribution, sign, layout
                        )
                        baseline_source = (
                            sign
                            | (distribution << 1)
                            | (direction << 2)
                            | (x << 6)
                            | (y << (6 + layout.x_bits))
                        )
                        optimized_target = logical_basis_destination(
                            optimized_source, layout
                        )
                        baseline_target = direct_code_basis_destination(
                            baseline_source, layout
                        )
                        optimized_coordinates = (
                            (optimized_target >> (6 + layout.x_bits)) & (layout.ny - 1),
                            (optimized_target >> 6) & (layout.nx - 1),
                        )
                        baseline_coordinates = (
                            (baseline_target >> (6 + layout.x_bits)) & (layout.ny - 1),
                            (baseline_target >> 6) & (layout.nx - 1),
                        )
                        if optimized_coordinates != baseline_coordinates:
                            raise AssertionError(
                                "optimized and direct-code maps disagree on a valid population"
                            )

    optimized_count = len(gates)
    baseline_count = len(baseline_gates)

    return {
        "grid": [layout.ny, layout.nx],
        "qubits": layout.n_qubits,
        "basis_states_checked": layout.state_dimension,
        "valid_population_label_states": layout.ny * layout.nx * 9 * 2 * 2,
        "padded_direction_label_states": (
            layout.state_dimension - layout.ny * layout.nx * 9 * 2 * 2
        ),
        "valid_population_basis_labels_checked": checked_valid,
        "all_basis_destinations_unique": len(destinations) == layout.state_dimension,
        "inverse_checked_on_all_basis_states": True,
        "periodic_return_steps": return_period,
        "periodic_return_checked_on_all_basis_states": True,
        "four_step_periodic_return_checked_on_all_basis_states": return_period == 4,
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
            "periodic_return_steps": return_period,
            "periodic_return_checked_on_all_basis_states": True,
            "four_step_periodic_return_checked_on_all_basis_states": return_period == 4,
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
) -> dict[str, Any]:
    """Compare ideal encoded streaming with independent populations and counts."""
    if shots <= 0:
        raise ValueError("shots must be positive")
    layout = layout_for_shape(np.asarray(flow).shape[:2])
    source_state, normalization = encode_signed_populations(flow, phase)
    streamed_state = apply_streaming(
        source_state, periodic_streaming_gates(layout), layout
    )
    decoded_flow, decoded_phase = decode_signed_probabilities(
        np.abs(streamed_state) ** 2, normalization, layout.shape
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
    sampled_flow, sampled_phase = decode_signed_probabilities(
        counts / shots, normalization, layout.shape
    )
    sampled_errors = {
        "flow_max_abs": float(np.max(np.abs(sampled_flow - reference_flow))),
        "phase_max_abs": float(np.max(np.abs(sampled_phase - reference_phase))),
        "flow_rms_abs": float(np.sqrt(np.mean((sampled_flow - reference_flow) ** 2))),
        "phase_rms_abs": float(
            np.sqrt(np.mean((sampled_phase - reference_phase) ** 2))
        ),
    }
    return {
        "execution": "logical NumPy statevector permutation plus ideal multinomial count sample; no Qiskit, noise model, backend, or QPU",
        "normalization_l1": normalization,
        "shots": shots,
        "seed": seed,
        "source_probability_normalization_error": abs(
            float(np.sum(np.abs(source_state) ** 2)) - 1.0
        ),
        "exact_decoded_vs_classical_max_abs_error": exact_error,
        "sampled_population_errors": sampled_errors,
        "sampled_count_total": int(np.sum(counts)),
        "sampled_counts": counts.tolist(),
        "nonzero_population_values": int(
            np.count_nonzero(flow) + np.count_nonzero(phase)
        ),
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
    layout = layout_for_shape(state.flow.shape[:2])
    collided, phi_before, density_before, velocity_before = lbm._collide_state(
        state, params
    )
    amplitudes, normalization = encode_signed_populations(collided.flow, collided.phase)
    streamed = apply_streaming(amplitudes, periodic_streaming_gates(layout), layout)
    flow, phase = decode_signed_probabilities(
        np.abs(streamed) ** 2, normalization, layout.shape
    )
    result = lbm.LBMState(flow=flow, phase=phase, step=state.step + 1)
    projection = lbm.PhaseBoundsProjectionDiagnostics()
    profile_correction = lbm.ProfileFluxCorrectionDiagnostics()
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
    elif params.phase_bounds_policy == "mass_conservative_flux":
        result, projection = lbm.apply_phase_bounds_flux_correction(result, params)
    if params.profile_correction_width is not None:
        result, profile_correction = lbm.apply_profile_flux_correction(result, params)
    diagnostics = lbm._step_diagnostics(
        phi_before,
        density_before,
        velocity_before,
        result,
        params,
        projection,
        profile_correction,
    )
    return result, diagnostics
