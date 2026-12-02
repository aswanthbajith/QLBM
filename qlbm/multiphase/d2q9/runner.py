"""Run the new two-phase kinetic timestep through explicit local execution modes.

This module coordinates the classical D2Q9 solver, an exact NumPy logical
streaming path, and optional ideal Qiskit Statevector sampling. Collision,
forces, amplitude loading, decoding, and any enabled profile correction remain
classical. No mode in this module submits work to physical quantum hardware.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal

import numpy as np

from . import reference
from . import solver as lbm
from . import streaming as transport

ExecutionMode = Literal["classical", "logical_exact", "qiskit_sampled"]
EXECUTION_MODES = ("classical", "logical_exact", "qiskit_sampled")


@dataclass(frozen=True)
class SolverRun:
    """Final state, per-step diagnostics, and explicit execution accounting."""

    state: lbm.LBMState
    diagnostics: tuple[lbm.LBMDiagnostics, ...]
    report: dict[str, Any]


def _validate_step_count(steps: int) -> int:
    if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)):
        raise ValueError("steps must be a nonnegative integer")
    if steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    return int(steps)


def _qiskit_version() -> str | None:
    try:
        return version("qiskit")
    except PackageNotFoundError:
        return None


def run_solver(
    initial_state: lbm.LBMState,
    params: lbm.LBMParameters = lbm.LBMParameters(),
    *,
    steps: int,
    mode: ExecutionMode = "classical",
    shots: int | None = None,
    seed: int = 0,
) -> SolverRun:
    """Advance ``steps`` using one of the explicitly named local modes.

    ``classical`` calls the vectorized D2Q9 timestep. ``logical_exact`` performs
    classical collision, NumPy amplitude loading, reversible logical streaming,
    and exact decode. ``qiskit_sampled`` performs that hybrid step with ideal
    Qiskit Statevector sampling and classical feedback. The latter is not a
    noisy simulation, backend run, or physical measurement.
    """
    count = _validate_step_count(steps)
    if mode not in EXECUTION_MODES:
        raise ValueError(f"mode must be one of {EXECUTION_MODES}")
    lbm._validate_state(initial_state)
    sample_shots: int | None = None
    if mode == "qiskit_sampled":
        if (
            isinstance(shots, (bool, np.bool_))
            or not isinstance(shots, (int, np.integer))
            or shots <= 0
        ):
            raise ValueError("qiskit_sampled mode requires positive integer shots")
        if (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        sample_shots = int(shots)
    elif shots is not None:
        raise ValueError("shots are only valid in qiskit_sampled mode")

    current = initial_state
    diagnostics: list[lbm.LBMDiagnostics] = []
    sample_reports: list[dict[str, Any]] = []
    for index in range(count):
        if mode == "classical":
            current, step_diagnostics = lbm.step(current, params)
        elif mode == "logical_exact":
            current, step_diagnostics = transport.logical_hybrid_step_exact(
                current, params
            )
        else:
            from . import qiskit_hybrid

            if sample_shots is None:
                raise AssertionError("sample shots were not validated")
            sampled = qiskit_hybrid.sampled_logical_step(
                current,
                params,
                shots=sample_shots,
                seed=int(seed) + index,
            )
            current = sampled.state
            step_diagnostics = sampled.diagnostics
            sample_reports.append(sampled.report)
        diagnostics.append(step_diagnostics)

    resources: dict[str, Any] = {
        "grid": [int(value) for value in initial_state.flow.shape[:2]],
        "cells": int(np.prod(initial_state.flow.shape[:2])),
        "population_values_in_classical_state": int(
            initial_state.flow.size + initial_state.phase.size
        ),
        "classical_collision_and_force_steps": count,
        "phase_bounds_policy": params.phase_bounds_policy,
        "phase_bounds_correction_applied_steps": sum(
            int(item.phase_bounds_projection_applied) for item in diagnostics
        ),
        "classical_phase_bounds_bisection_iterations": sum(
            item.phase_bounds_projection_iterations for item in diagnostics
        ),
        "classical_flux_reconstruction_fft_pairs": sum(
            int(item.phase_bounds_projection_flux_reconstruction_applied)
            for item in diagnostics
        ),
        "classical_profile_correction_applied_steps": sum(
            int(item.profile_flux_correction_applied) for item in diagnostics
        ),
        "physical_qpu_jobs": 0,
        "backend_target": None,
        "noise_model": None,
        "quantum_advantage_claimed": False,
    }
    execution: dict[str, Any] = {
        "mode": mode,
        "state_preparation": "not applicable"
        if mode == "classical"
        else "direct amplitude loading from a classically known population state",
        "collision_and_force_evaluation": "classical",
        "streaming": "classical periodic permutation"
        if mode == "classical"
        else "signed reversible logical periodic permutation",
        "measurement_feedback": mode == "qiskit_sampled" and count > 0,
        "physical_hardware_execution": False,
        "phase_bounds_correction": {
            "reject": "none; an out-of-range streamed phase is rejected",
            "mass_conservative_l2": "classical global mass-constrained box projection after streaming",
            "mass_conservative_flux": "classical global box target, periodic FFT face-flux reconstruction, and flow-momentum re-anchoring after streaming",
        }[params.phase_bounds_policy],
        "profile_correction": (
            "classical finite-difference substep"
            if params.profile_correction_width is not None
            else "disabled"
        ),
    }
    if mode != "classical":
        layout = transport.layout_for_shape(initial_state.flow.shape[:2])
        gates = transport.periodic_streaming_gates(layout)
        resources.update(
            {
                "logical_qubits": layout.n_qubits,
                "statevector_dimension": layout.state_dimension,
                "complex128_statevector_bytes_lower_bound": 16 * layout.state_dimension,
                "logical_streaming_controlled_x_operations_per_step": len(gates),
                "logical_streaming_max_controls": max(
                    len(gate.controls) for gate in gates
                ),
                "population_state_preparation_gate_cost": "not estimated; direct known-state loading is not a scalable preparation algorithm",
            }
        )
    if mode == "logical_exact":
        execution["statevector_simulation"] = (
            "not executed (zero steps)"
            if count == 0
            else "NumPy exact logical amplitude permutation"
        )
    elif mode == "qiskit_sampled":
        if sample_shots is None:
            raise AssertionError("sample shots were not validated")
        execution["statevector_simulation"] = (
            "not executed (zero steps)"
            if count == 0
            else "Qiskit ideal Statevector; no circuit noise"
        )
        execution["qiskit_version"] = _qiskit_version()
        resources.update(
            {
                "shots_per_step": sample_shots,
                "total_shots": sample_shots * count,
                "measurement_bits_per_shot": int(resources["logical_qubits"]),
                "total_measurement_bits": int(resources["logical_qubits"])
                * sample_shots
                * count,
            }
        )
    report: dict[str, Any] = {
        "execution": execution,
        "resources": resources,
        "seed": int(seed) if mode == "qiskit_sampled" else None,
        "steps_requested": count,
        "steps_completed": len(diagnostics),
        "model_parameters": asdict(params),
        "diagnostics": [asdict(item) for item in diagnostics],
        "sample_reports": sample_reports,
    }
    return SolverRun(current, tuple(diagnostics), report)


def run_independent_reference(
    initial_state: lbm.LBMState,
    params: lbm.LBMParameters = lbm.LBMParameters(),
    *,
    steps: int,
    max_cells: int = 16,
) -> SolverRun:
    """Advance the separately written scalar D2Q9 reference implementation."""
    count = _validate_step_count(steps)
    lbm._validate_state(initial_state)
    if (
        isinstance(max_cells, (bool, np.bool_))
        or not isinstance(max_cells, (int, np.integer))
        or max_cells < 16
    ):
        raise ValueError("max_cells must be an integer of at least 16")
    if int(np.prod(initial_state.flow.shape[:2])) > max_cells:
        raise ValueError(
            f"independent D2Q9 reference is limited to at most {max_cells} cells"
        )
    current = initial_state
    diagnostics: list[lbm.LBMDiagnostics] = []
    for _ in range(count):
        current, step_diagnostics = reference.step(current, params, max_cells=max_cells)
        diagnostics.append(step_diagnostics)
    return SolverRun(
        current,
        tuple(diagnostics),
        {
            "execution": {
                "mode": "independent_scalar_reference",
                "physical_hardware_execution": False,
            },
            "model_parameters": asdict(params),
            "grid": [int(value) for value in initial_state.flow.shape[:2]],
            "max_cells": int(max_cells),
            "steps_requested": count,
            "steps_completed": len(diagnostics),
            "diagnostics": [asdict(item) for item in diagnostics],
        },
    )


def compare_states(
    actual: lbm.LBMState,
    expected: lbm.LBMState,
    params: lbm.LBMParameters = lbm.LBMParameters(),
) -> dict[str, float]:
    """Return population and macroscopic max-error metrics for two states."""
    if actual.step != expected.step:
        raise ValueError("actual and expected states must have the same step")
    if (
        actual.flow.shape != expected.flow.shape
        or actual.phase.shape != expected.phase.shape
    ):
        raise ValueError("actual and expected states must have matching shapes")
    if not (
        np.isfinite(actual.flow).all()
        and np.isfinite(actual.phase).all()
        and np.isfinite(expected.flow).all()
        and np.isfinite(expected.phase).all()
    ):
        raise ValueError("actual and expected populations must be finite")
    phi_actual, pressure_actual, velocity_actual, _mu, _force = lbm.macros(
        actual, params
    )
    phi_expected, pressure_expected, velocity_expected, _mu, _force = lbm.macros(
        expected, params
    )
    return {
        "flow_population_max_abs": float(np.max(np.abs(actual.flow - expected.flow))),
        "phase_population_max_abs": float(
            np.max(np.abs(actual.phase - expected.phase))
        ),
        "order_parameter_max_abs": float(np.max(np.abs(phi_actual - phi_expected))),
        "pressure_max_abs": float(np.max(np.abs(pressure_actual - pressure_expected))),
        "velocity_max_abs": float(np.max(np.abs(velocity_actual - velocity_expected))),
    }
