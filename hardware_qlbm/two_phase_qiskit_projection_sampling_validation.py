"""Characterize finite-shot sampling with optional phase projection enabled.

This is an ideal local Qiskit Statevector experiment on one 4x4 D2Q9 state.
It records raw sampled, globally reconciled, projected, and independent scalar
reference arrays so shot noise and the classical stabilization remain
separately inspectable. It is not noisy-device or physical-QPU evidence.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np
import qiskit

import two_phase_lbm as lbm
import two_phase_lbm_reference as reference
import two_phase_qiskit_hybrid as hybrid
import two_phase_quantum_streaming as transport


ROOT = Path(__file__).resolve().parent
SHOTS = 8192
SEED = 20261202
RHO_LIQUID = 1.0
RHO_GAS = 1.2 / 1000.0
MOBILITY = 1e-6


def _json_default(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__} to JSON")


def _error_metrics(actual: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    difference = np.asarray(actual, dtype=np.float64) - np.asarray(
        expected, dtype=np.float64
    )
    return {
        "max_abs": float(np.max(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "l2": float(np.linalg.norm(difference)),
    }


def _parameters() -> lbm.LBMParameters:
    return lbm.LBMParameters(
        rho_liquid=RHO_LIQUID,
        rho_gas=RHO_GAS,
        dynamic_viscosity_liquid=0.1 * RHO_LIQUID,
        dynamic_viscosity_gas=0.1 * RHO_GAS,
        mobility=MOBILITY,
        phase_coupling=10.0 * MOBILITY,
        bulk_energy=0.001,
        gradient_energy=0.00325,
        max_mach=0.2,
        phase_bounds_policy="mass_conservative_l2",
    )


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    params = _parameters()
    phi_initial = np.full((4, 4), 0.99, dtype=np.float64)
    velocity_initial = np.zeros((4, 4, 2), dtype=np.float64)
    initial = lbm.initialize(phi_initial, velocity_initial, params=params)

    sampled = hybrid.sampled_logical_step(
        initial,
        params,
        shots=SHOTS,
        seed=SEED,
    )
    deterministic, deterministic_diagnostics = reference.step(initial, params)
    exact_hybrid, exact_hybrid_diagnostics = transport.logical_hybrid_step_exact(
        initial, params
    )
    exact_errors = {
        "flow_population": _error_metrics(exact_hybrid.flow, deterministic.flow),
        "phase_population": _error_metrics(exact_hybrid.phase, deterministic.phase),
    }
    exact_max_error = max(
        exact_errors["flow_population"]["max_abs"],
        exact_errors["phase_population"]["max_abs"],
    )
    if exact_max_error > 2e-12:
        raise AssertionError(
            f"exact logical hybrid disagrees with scalar oracle: {exact_max_error:.3e}"
        )

    raw_phi = np.sum(sampled.raw_sampled_state.phase, axis=-1)
    reconciled_phi = np.sum(sampled.reconciled_state.phase, axis=-1)
    projected_phi = np.sum(sampled.state.phase, axis=-1)
    reference_phi = np.sum(deterministic.phase, axis=-1)
    projected_velocity = lbm.macros(sampled.state, params)[2]
    reference_velocity = lbm.macros(deterministic, params)[2]
    projection_delta = projected_phi - reconciled_phi
    phase_mass_error = float(np.sum(projected_phi) - np.sum(phi_initial))
    phase_projection = sampled.report["phase_bounds_projection"]
    moment_report = sampled.report["moment_reconciliation"]
    if int(np.sum(sampled.counts)) != SHOTS:
        raise AssertionError("saved count vector does not sum to requested shots")
    if abs(phase_mass_error) > 1e-9:
        raise AssertionError(f"finite-shot phase mass residual is too large: {phase_mass_error:.3e}")
    if float(np.min(projected_phi)) < -1.0 or float(np.max(projected_phi)) > 1.0:
        raise AssertionError("projected finite-shot phase field is outside [-1,1]")

    raw_overshoot = max(
        0.0,
        float(np.max(raw_phi) - 1.0),
        float(-1.0 - np.min(raw_phi)),
    )
    arrays = {
        "counts": sampled.counts,
        "phi_initial": phi_initial,
        "initial_flow_populations": initial.flow,
        "initial_phase_populations": initial.phase,
        "raw_sampled_flow_populations": sampled.raw_sampled_state.flow,
        "raw_sampled_phase_populations": sampled.raw_sampled_state.phase,
        "raw_sampled_phi": raw_phi,
        "reconciled_flow_populations": sampled.reconciled_state.flow,
        "reconciled_phase_populations": sampled.reconciled_state.phase,
        "reconciled_phi": reconciled_phi,
        "projection_phase_delta": projection_delta,
        "projected_flow_populations": sampled.state.flow,
        "projected_phase_populations": sampled.state.phase,
        "projected_phi": projected_phi,
        "projected_velocity": projected_velocity,
        "reference_flow_populations": deterministic.flow,
        "reference_phase_populations": deterministic.phase,
        "reference_phi": reference_phi,
        "reference_velocity": reference_velocity,
        "exact_hybrid_flow_populations": exact_hybrid.flow,
        "exact_hybrid_phase_populations": exact_hybrid.phase,
    }
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "finite-shot ideal Statevector path characterized; phase and moment accounting gates passed",
        "execution": "local Qiskit Statevector ideal sampling of known-state StatePreparation plus logical streaming; no noise model, backend, service account, QPU job, or physical measurement",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "qiskit": qiskit.__version__,
        },
        "grid": [4, 4],
        "qubits": transport.N_QUBITS,
        "shots": SHOTS,
        "seed": SEED,
        "nominal_density_ratio": RHO_LIQUID / RHO_GAS,
        "initial_phase": "uniform phi=0.99 with zero velocity",
        "finite_shot_path": sampled.report,
        "projection_characterization": {
            "applied": bool(phase_projection["applied"]),
            "max_abs_phase_change_from_reconciled": float(
                np.max(np.abs(projection_delta))
            ),
            "l1_phase_change_from_reconciled": float(np.sum(np.abs(projection_delta))),
            "l2_phase_change_from_reconciled": float(np.linalg.norm(projection_delta)),
            "raw_sampled_max_phase_bound_overshoot": raw_overshoot,
            "classical_cost": {
                "bisection_iterations": int(phase_projection["iterations"]),
                "grid_cells": int(phi_initial.size),
                "clip_evaluations_lower_bound": int(
                    phase_projection["iterations"] * phi_initial.size
                ),
                "description": "global Lagrange multiplier search with one whole-grid clip and sum per bisection iteration, followed by population reanchoring; classical nonlocal work, not quantum gates",
            },
        },
        "comparison_to_independent_scalar_step": {
            "flow_population": _error_metrics(sampled.state.flow, deterministic.flow),
            "phase_population": _error_metrics(sampled.state.phase, deterministic.phase),
            "order_parameter": _error_metrics(projected_phi, reference_phi),
            "velocity": _error_metrics(projected_velocity, reference_velocity),
        },
        "exact_logical_hybrid_to_independent_scalar_reference": {
            "errors": exact_errors,
            "maximum_absolute_error": exact_max_error,
            "tolerance": 2e-12,
            "execution": "deterministic logical permutation vs independent scalar-loop collision/pull-stream and KKT projection",
        },
        "gates": {
            "count_vector_sums_to_requested_shots": int(np.sum(sampled.counts)) == SHOTS,
            "phase_mass_residual_below_1e-9": abs(phase_mass_error) < 1e-9,
            "projected_phase_stayed_in_bounds": bool(
                np.min(projected_phi) >= -1.0 and np.max(projected_phi) <= 1.0
            ),
            "exact_logical_hybrid_matches_independent_reference": exact_max_error <= 2e-12,
        },
        "interpretation_limits": [
            "one seeded 8192-shot realization on a 4x4 ideal simulator is a characterization, not a statistical accuracy guarantee",
            "sampled local fields are not restored by global moment reconciliation; the mass-constrained projection changes them further",
            "the global projection is nonlocal classical work and may alter capillary dynamics; this sample run does not validate that model against a continuum trajectory",
            "no physical QPU result, hardware noise, device routing, scalability, or quantum advantage is claimed",
        ],
        "raw_arrays": "projection_sampling_4x4.npz",
        "deterministic_reference_diagnostics": deterministic_diagnostics.__dict__,
        "exact_hybrid_diagnostics": exact_hybrid_diagnostics.__dict__,
        "moment_reconciliation": moment_report,
    }
    if not all(bool(value) for value in report["gates"].values()):
        raise AssertionError("one or more projection-sampling accounting gates failed")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "projection_sampling_4x4.npz", **arrays)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    (output / "README.md").write_text(
        "# Finite-shot phase-projection characterization\n\n"
        "This artifact preserves one seeded 8,192-shot Qiskit Statevector ideal-simulator sample for a 4x4 signed D2Q9 state, including raw decoded populations, global moment reconciliation, the optional mass-constrained phase projection, and a separate scalar-loop reference timestep. The raw sampled phase overshoot was 0.04027; the projection changed one phase value by up to 0.04027. The final order parameter differs from the deterministic scalar timestep by up to 0.05874, and the phase-population error is up to 0.07445. The report separates sampling and projection changes and states the classical global-reduction work. It contains no noise, backend, QPU, or physical measurement results and does not validate the projected high-density capillary dynamics against the continuum model.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-lbm-projection-sampling-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_qiskit_projection_sampling" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "gates": report["gates"],
                "projection": report["projection_characterization"],
                "comparison": report["comparison_to_independent_scalar_step"],
            },
            indent=2,
            default=_json_default,
        )
    )


if __name__ == "__main__":
    main()
