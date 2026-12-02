"""Ideal finite-shot Qiskit hybrid step for the signed two-distribution LBM.

Classical collision and force evaluation produce the state-preparation input.
Qiskit's Statevector simulator applies the known-state preparation and logical
periodic streaming, then samples computational-basis outcomes. The sampled
populations are decoded and corrected only for global conserved moments before
they feed a later classical timestep. This is a simulator workflow, not QPU
execution or a claim of quantum advantage.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import solver as lbm
from . import streaming as transport

QISKIT_LOGICAL_PROBABILITY_TOLERANCE = 2e-8


@dataclass(frozen=True)
class SampledHybridStep:
    """One ideal Statevector-sampled step and its decoded result."""

    state: lbm.LBMState
    diagnostics: lbm.LBMDiagnostics
    counts: np.ndarray
    report: dict[str, Any]
    raw_sampled_state: lbm.LBMState
    reconciled_state: lbm.LBMState


def reconcile_global_moments(
    flow: np.ndarray,
    phase: np.ndarray,
    *,
    target_phase_mass: float,
    target_flow_population_sum: float,
    target_flow_momentum: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply uniform zero-mode corrections to shot-decoded signed populations.

    Phase mass, the zeroth flow-distribution moment, and total flow momentum
    are conserved by local collision plus periodic streaming. Sampling changes
    these global moments, so their known post-collision values are restored
    classically. The phase correction changes only the uniform mode; the flow
    momentum correction uses the D2Q9 isotropic second moment. No clipping or
    local rescaling is performed.
    """
    corrected_flow = np.asarray(flow, dtype=np.float64).copy()
    corrected_phase = np.asarray(phase, dtype=np.float64).copy()
    target_momentum = np.asarray(target_flow_momentum, dtype=np.float64)
    if (
        corrected_flow.ndim != 3
        or corrected_flow.shape[-1] != 9
        or corrected_phase.shape != corrected_flow.shape
    ):
        raise ValueError("flow and phase must have the same shape (ny, nx, 9)")
    if target_momentum.shape != (2,) or not np.isfinite(target_momentum).all():
        raise ValueError("target flow momentum must contain two finite components")
    if not (
        np.isfinite(corrected_flow).all()
        and np.isfinite(corrected_phase).all()
        and np.isfinite(target_phase_mass)
        and np.isfinite(target_flow_population_sum)
    ):
        raise ValueError("sampled populations and target moments must be finite")

    cell_count = int(np.prod(corrected_phase.shape[:2]))
    raw_phase_mass = float(np.sum(corrected_phase))
    raw_flow_sum = float(np.sum(corrected_flow))
    raw_flow_momentum = np.sum(
        np.einsum("...i,id->...d", corrected_flow, lbm.C), axis=(0, 1)
    )

    phase_mass_correction = float(target_phase_mass - raw_phase_mass)
    flow_sum_correction = float(target_flow_population_sum - raw_flow_sum)
    momentum_correction = target_momentum - raw_flow_momentum

    # A rest-population zero-mode shift changes the zeroth moment only.
    corrected_phase[..., 0] += phase_mass_correction / cell_count
    corrected_flow[..., 0] += flow_sum_correction / cell_count

    # D2Q9 gives sum_i w_i c_i c_i^T = cs^2 I and sum_i w_i c_i = 0.
    momentum_per_cell = momentum_correction / cell_count
    corrected_flow += (
        lbm.W * np.einsum("id,d->i", lbm.C, momentum_per_cell)[None, None, :] / lbm.CS2
    )

    final_phase_mass = float(np.sum(corrected_phase))
    final_flow_sum = float(np.sum(corrected_flow))
    final_flow_momentum = np.sum(
        np.einsum("...i,id->...d", corrected_flow, lbm.C), axis=(0, 1)
    )
    residual = max(
        abs(final_phase_mass - target_phase_mass),
        abs(final_flow_sum - target_flow_population_sum),
        float(np.max(np.abs(final_flow_momentum - target_momentum))),
    )
    if residual > 2e-12 * max(
        1.0,
        abs(target_phase_mass),
        abs(target_flow_population_sum),
        float(np.max(np.abs(target_momentum))),
    ):
        raise ArithmeticError(
            f"shot reconstruction failed global-moment correction: {residual:.3e}"
        )

    report: dict[str, Any] = {
        "target_phase_mass": float(target_phase_mass),
        "raw_sampled_phase_mass": raw_phase_mass,
        "phase_mass_correction": phase_mass_correction,
        "target_flow_population_sum": float(target_flow_population_sum),
        "raw_sampled_flow_population_sum": raw_flow_sum,
        "flow_population_sum_correction": flow_sum_correction,
        "target_flow_momentum": target_momentum.tolist(),
        "raw_sampled_flow_momentum": raw_flow_momentum.tolist(),
        "flow_momentum_correction": momentum_correction.tolist(),
        "final_max_global_moment_residual": residual,
    }
    return corrected_flow, corrected_phase, report


def sampled_logical_step(
    state: lbm.LBMState,
    params: lbm.LBMParameters,
    *,
    shots: int,
    seed: int,
) -> SampledHybridStep:
    """Run one ideal finite-shot Qiskit simulation and classical feedback step."""
    if shots <= 0:
        raise ValueError("shots must be positive")
    layout = transport.layout_for_shape(state.flow.shape[:2])
    try:
        from qiskit.quantum_info import Statevector
    except ImportError as error:
        raise RuntimeError(
            "use the optional interpreter documented in QPU_SDK_SETUP.md"
        ) from error

    try:
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import StatePreparation, XGate
        from qiskit.quantum_info import Statevector
    except ImportError as error:
        raise RuntimeError(
            "qiskit_sampled mode requires the optional Qiskit dependencies"
        ) from error

    collided, phi_before, density_before, velocity_before = lbm._collide_state(
        state, params
    )
    target_phase_mass = float(np.sum(phi_before))
    target_flow_sum = float(np.sum(collided.flow))
    target_flow_momentum = np.sum(
        np.einsum("...i,id->...d", collided.flow, lbm.C), axis=(0, 1)
    )
    amplitudes, normalization = transport.encode_signed_populations(
        collided.flow, collided.phase
    )
    streaming_gates = transport.periodic_streaming_gates(layout)
    circuit = QuantumCircuit(layout.n_qubits)
    circuit.append(StatePreparation(amplitudes), range(layout.n_qubits))
    if streaming_gates:
        circuit.barrier()
    for gate in streaming_gates:
        control_state = sum(value << bit for bit, value in enumerate(gate.values))
        operation = XGate().control(
            len(gate.controls), ctrl_state=control_state, annotated=True
        )
        circuit.append(operation, [*gate.controls, gate.target])
    statevector = Statevector.from_instruction(circuit)
    expected_streamed = transport.apply_streaming(amplitudes, streaming_gates, layout)
    ideal_probability_error = float(
        np.max(np.abs(np.abs(statevector.data) ** 2 - np.abs(expected_streamed) ** 2))
    )
    if ideal_probability_error > QISKIT_LOGICAL_PROBABILITY_TOLERANCE:
        raise ArithmeticError(
            "Qiskit logical circuit probabilities disagree with the independent NumPy stream: "
            f"{ideal_probability_error:.3e}"
        )
    statevector.seed(int(seed))
    raw_counts = statevector.sample_counts(shots=int(shots))

    counts = np.zeros(layout.state_dimension, dtype=np.int64)
    for bitstring, count in raw_counts.items():
        # Qiskit displays q_(n-1)...q_0, so base-2 parsing recovers the
        # repository's little-endian integer label (q0 is its least-significant bit).
        counts[int(str(bitstring).replace(" ", ""), 2)] += int(count)
    if int(np.sum(counts)) != shots:
        raise ArithmeticError("Qiskit simulator returned the wrong shot total")

    sampled_flow, sampled_phase = transport.decode_signed_probabilities(
        counts / float(shots), normalization, layout.shape
    )
    raw_sampled_state = lbm.LBMState(
        flow=sampled_flow,
        phase=sampled_phase,
        step=state.step + 1,
    )
    flow, phase, moment_report = reconcile_global_moments(
        sampled_flow,
        sampled_phase,
        target_phase_mass=target_phase_mass,
        target_flow_population_sum=target_flow_sum,
        target_flow_momentum=target_flow_momentum,
    )
    reconciled_state = lbm.LBMState(
        flow=flow,
        phase=phase,
        step=state.step + 1,
    )
    result = reconciled_state
    projection = lbm.PhaseBoundsProjectionDiagnostics()
    profile_correction = lbm.ProfileFluxCorrectionDiagnostics()
    if params.phase_bounds_policy == "mass_conservative_l2":
        raw_phi = np.sum(result.phase, axis=-1)
        result, projection = lbm.project_state_phase_mass_conservatively(
            result, target_phase_mass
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
    report: dict[str, Any] = {
        "execution": "Qiskit Statevector ideal sampling of StatePreparation plus logical streaming; no noise, backend, or QPU",
        "shots": int(shots),
        "seed": int(seed),
        "grid": [layout.ny, layout.nx],
        "qubits": layout.n_qubits,
        "classical_measurement_bits_per_shot": layout.n_qubits,
        "l1_population_normalization": normalization,
        "ideal_qiskit_probability_max_abs_error_vs_logical_reference": (
            ideal_probability_error
        ),
        "ideal_qiskit_probability_comparison_tolerance": (
            QISKIT_LOGICAL_PROBABILITY_TOLERANCE
        ),
        "raw_sampled_phase_range": [
            float(np.min(np.sum(sampled_phase, axis=-1))),
            float(np.max(np.sum(sampled_phase, axis=-1))),
        ],
        "moment_reconciliation": moment_report,
        "phase_bounds_projection": projection.__dict__,
        "profile_flux_correction": profile_correction.__dict__,
        "diagnostics": diagnostics.__dict__,
        "phase_range_after": [diagnostics.min_phi, diagnostics.max_phi],
        "sampled_counts_decoded_into_returned_state_for_classical_feedback": True,
    }
    return SampledHybridStep(
        state=result,
        diagnostics=diagnostics,
        counts=counts,
        report=report,
        raw_sampled_state=raw_sampled_state,
        reconciled_state=reconciled_state,
    )
