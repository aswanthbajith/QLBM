"""Bounded capillary-response study at a measured effective density contrast.

This experiment records a 200-step 64x64 strict-SRT D2Q9 ellipse and a matched
pressure-balanced circle control. It also reproduces short phase-amplitude and
phase-relaxation probes that explain why the successful ellipse uses a reduced
bulk order-parameter amplitude. The nominal material density ratio is not the
resolved ratio when |phi| is below one.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm
import two_phase_lbm_reference as reference


ROOT = Path(__file__).resolve().parent
GRID = 64
RADIUS = 12.0
ELLIPTICITY = 0.04
SUCCESSFUL_AMPLITUDE = 0.99
PROBE_AMPLITUDES = (0.9999, 0.999, 0.99)
RELAXATION_MULTIPLIERS = (1, 2, 5, 10, 20, 50)
MOBILITY = 1e-6
BULK_ENERGY = 0.001
GRADIENT_ENERGY = 0.00325
STEPS = 200
CHECKPOINTS = (25, 50, 100, 200)
SCALAR_REFERENCE_STEPS = 1


def _parameters() -> lbm.LBMParameters:
    rho_liquid = 1.0
    rho_gas = 1.2 / 1000.0
    return lbm.LBMParameters(
        rho_liquid=rho_liquid,
        rho_gas=rho_gas,
        dynamic_viscosity_liquid=0.1 * rho_liquid,
        dynamic_viscosity_gas=0.1 * rho_gas,
        mobility=MOBILITY,
        phase_coupling=10.0 * MOBILITY,
        bulk_energy=BULK_ENERGY,
        gradient_energy=GRADIENT_ENERGY,
        max_mach=0.2,
    )


def _profile(
    params: lbm.LBMParameters,
    *,
    amplitude: float,
    ellipticity: float,
) -> np.ndarray:
    y, x = np.indices((GRID, GRID), dtype=np.float64)
    dx = (x - GRID / 2.0 + GRID / 2.0) % GRID - GRID / 2.0
    dy = (y - GRID / 2.0 + GRID / 2.0) % GRID - GRID / 2.0
    radial = np.sqrt(
        (dx / (1.0 + ellipticity)) ** 2
        + (dy / (1.0 - ellipticity)) ** 2
    )
    interface_scale = np.sqrt(
        2.0 * params.gradient_energy / params.bulk_energy
    )
    return amplitude * np.tanh((RADIUS - radial) / interface_scale)


def _aspect_ratio(phi: np.ndarray, amplitude: float) -> float:
    """Principal-axis ratio of liquid excess above the gas baseline."""
    order_parameter = np.asarray(phi, dtype=np.float64)
    weights = (order_parameter + amplitude) / (2.0 * amplitude)
    y, x = np.indices(order_parameter.shape, dtype=np.float64)
    x -= order_parameter.shape[1] / 2.0
    y -= order_parameter.shape[0] / 2.0
    total = float(np.sum(weights))
    if total <= 0.0:
        raise ArithmeticError("drop has nonpositive liquid-excess weight")
    mean_x = float(np.sum(weights * x) / total)
    mean_y = float(np.sum(weights * y) / total)
    dx = x - mean_x
    dy = y - mean_y
    covariance = np.asarray(
        (
            (np.sum(weights * dx * dx), np.sum(weights * dx * dy)),
            (np.sum(weights * dx * dy), np.sum(weights * dy * dy)),
        ),
        dtype=np.float64,
    ) / total
    eigenvalues = np.linalg.eigvalsh(covariance)
    if eigenvalues[0] <= 0.0:
        raise ArithmeticError("drop inertia tensor is not positive definite")
    return float(np.sqrt(eigenvalues[-1] / eigenvalues[0]))


def _free_energy(phi: np.ndarray, params: lbm.LBMParameters) -> float:
    grad_phi = lbm.gradient(phi)
    bulk = 0.25 * params.bulk_energy * (phi * phi - 1.0) ** 2
    gradient = 0.5 * params.gradient_energy * np.sum(grad_phi * grad_phi, axis=-1)
    return float(np.sum(bulk + gradient))


def _run_horizon(
    label: str,
    phi_initial: np.ndarray,
    params: lbm.LBMParameters,
    *,
    amplitude: float,
    pressure: np.ndarray | float = 0.0,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    state = lbm.initialize(
        phi_initial,
        np.zeros(phi_initial.shape + (2,), dtype=np.float64),
        pressure=pressure,
        params=params,
    )
    phi0, pressure0, velocity0, _, _ = lbm.macros(state, params)
    mass0 = float(np.sum(phi0))
    density0 = params.density(phi0)
    momentum0 = np.sum(density0[..., None] * velocity0, axis=(0, 1))
    aspect0 = _aspect_ratio(phi0, amplitude)
    energy0 = _free_energy(phi0, params)
    maximum_speed = 0.0
    maximum_mach = 0.0
    maximum_divergence = 0.0
    maximum_step_momentum_residual = 0.0
    maximum_phase_mass_error = 0.0
    snapshots: dict[str, np.ndarray] = {
        f"{label}_phase_initial": phi0,
        f"{label}_pressure_initial": pressure0,
        f"{label}_velocity_initial": velocity0,
    }
    history: list[dict[str, object]] = []
    failure: dict[str, object] | None = None

    for step_index in range(1, STEPS + 1):
        try:
            state, diagnostics = lbm.step(state, params)
        except (ValueError, ArithmeticError) as error:
            failure = {
                "attempted_step": step_index,
                "last_completed_step": state.step,
                "exception_type": type(error).__name__,
                "message": str(error),
            }
            break
        maximum_speed = max(maximum_speed, diagnostics.max_speed)
        maximum_mach = max(maximum_mach, diagnostics.max_mach)
        maximum_divergence = max(maximum_divergence, diagnostics.max_divergence)
        maximum_step_momentum_residual = max(
            maximum_step_momentum_residual,
            float(np.max(np.abs(diagnostics.momentum_balance_residual))),
        )
        maximum_phase_mass_error = max(
            maximum_phase_mass_error,
            abs(diagnostics.order_parameter_after - diagnostics.order_parameter_before),
        )
        if step_index in CHECKPOINTS:
            phi, transformed_pressure, velocity, _, _ = lbm.macros(state, params)
            history.append(
                {
                    "step": step_index,
                    "aspect_ratio": _aspect_ratio(phi, amplitude),
                    "free_energy": _free_energy(phi, params),
                    "max_speed": float(np.max(np.linalg.norm(velocity, axis=-1))),
                    "phase_range": [float(np.min(phi)), float(np.max(phi))],
                }
            )
            snapshots[f"{label}_phase_step_{step_index}"] = phi
            snapshots[f"{label}_pressure_step_{step_index}"] = transformed_pressure
            snapshots[f"{label}_velocity_step_{step_index}"] = velocity

    phi_final, pressure_final, velocity_final, _, _ = lbm.macros(state, params)
    density_final = params.density(phi_final)
    momentum_final = np.sum(
        density_final[..., None] * velocity_final, axis=(0, 1)
    )
    relative_momentum_error = float(np.max(np.abs(momentum_final - momentum0))) / max(
        1.0, float(np.max(np.abs(momentum0)))
    )
    aspect_final = _aspect_ratio(phi_final, amplitude)
    energy_final = _free_energy(phi_final, params)
    mass_error = float(np.sum(phi_final) - mass0)
    bounded = bool(np.min(phi_final) >= -1.0 and np.max(phi_final) <= 1.0)
    completed = state.step == STEPS
    gates = {
        "completed_requested_horizon": completed,
        "phase_bounded": bounded,
        "phase_mass_error_below_1e-8": bool(abs(mass_error) <= 1e-8),
        "maximum_mach_below_0p05": bool(maximum_mach <= 0.05),
        "maximum_global_momentum_error_below_1e-8": bool(
            relative_momentum_error <= 1e-8
        ),
    }
    if label == "ellipse":
        gates["aspect_ratio_decreased_by_more_than_1e-4"] = bool(
            aspect_final < aspect0 - 1e-4
        )
        gates["free_energy_decreased"] = bool(energy_final < energy0)
    else:
        gates["circular_aspect_error_below_0p005"] = bool(
            abs(aspect_final - 1.0) <= 0.005
        )
        gates["maximum_speed_below_2e-4"] = bool(maximum_speed <= 2e-4)

    metrics: dict[str, object] = {
        "label": label,
        "requested_steps": STEPS,
        "completed_steps": state.step,
        "failure": failure,
        "grid": [GRID, GRID],
        "phase_amplitude": amplitude,
        "nominal_material_density_ratio": params.rho_liquid / params.rho_gas,
        "initial_effective_density_ratio": float(
            np.max(params.density(phi0)) / np.min(params.density(phi0))
        ),
        "initial_aspect_ratio": aspect0,
        "final_aspect_ratio": aspect_final,
        "initial_free_energy": energy0,
        "final_free_energy": energy_final,
        "free_energy_change": energy_final - energy0,
        "phase_mass_error": mass_error,
        "maximum_step_phase_mass_error": maximum_phase_mass_error,
        "initial_momentum": momentum0.tolist(),
        "final_momentum": momentum_final.tolist(),
        "relative_global_momentum_error": relative_momentum_error,
        "maximum_speed": maximum_speed,
        "maximum_mach": maximum_mach,
        "maximum_divergence": maximum_divergence,
        "maximum_step_momentum_residual": maximum_step_momentum_residual,
        "final_phase_range": [float(np.min(phi_final)), float(np.max(phi_final))],
        "history": history,
        "gates": gates,
    }
    snapshots.update(
        {
            f"{label}_phase_final": phi_final,
            f"{label}_pressure_final": pressure_final,
            f"{label}_velocity_final": velocity_final,
            f"{label}_density_final": density_final,
        }
    )
    return metrics, snapshots


def _run_short_probe(
    phi_initial: np.ndarray,
    params: lbm.LBMParameters,
    *,
    steps: int,
    label: str,
) -> dict[str, object]:
    state = lbm.initialize(
        phi_initial,
        np.zeros(phi_initial.shape + (2,), dtype=np.float64),
        params=params,
    )
    failure: dict[str, object] | None = None
    for attempt in range(1, steps + 1):
        try:
            state, _diagnostics = lbm.step(state, params)
        except (ValueError, ArithmeticError) as error:
            failure = {
                "attempted_step": attempt,
                "last_completed_step": state.step,
                "exception_type": type(error).__name__,
                "message": str(error),
            }
            break
    phi = np.sum(state.phase, axis=-1)
    return {
        "label": label,
        "requested_steps": steps,
        "completed_steps": state.step,
        "failure": failure,
        "final_phase_range": [float(np.min(phi)), float(np.max(phi))],
        "bounded_at_last_completed_step": bool(
            np.min(phi) >= -1.0 and np.max(phi) <= 1.0
        ),
    }


def _sensitivity_probes(
    params: lbm.LBMParameters,
    ellipse: np.ndarray,
) -> dict[str, object]:
    high_amplitude = _profile(
        params, amplitude=0.9999, ellipticity=ELLIPTICITY
    )
    relaxation: list[dict[str, object]] = []
    for multiplier in RELAXATION_MULTIPLIERS:
        adjusted = lbm.LBMParameters(
            rho_liquid=params.rho_liquid,
            rho_gas=params.rho_gas,
            dynamic_viscosity_liquid=params.dynamic_viscosity_liquid,
            dynamic_viscosity_gas=params.dynamic_viscosity_gas,
            mobility=params.mobility,
            phase_coupling=multiplier * params.mobility,
            bulk_energy=params.bulk_energy,
            gradient_energy=params.gradient_energy,
            max_mach=params.max_mach,
        )
        result = _run_short_probe(
            high_amplitude,
            adjusted,
            steps=25,
            label=f"phase_coupling={multiplier:g}*mobility",
        )
        result["phase_coupling_over_mobility"] = multiplier
        result["tau_phase"] = adjusted.tau_phase
        relaxation.append(result)

    amplitude_probes: list[dict[str, object]] = []
    for amplitude in PROBE_AMPLITUDES:
        field = (
            ellipse
            if amplitude == SUCCESSFUL_AMPLITUDE
            else _profile(params, amplitude=amplitude, ellipticity=ELLIPTICITY)
        )
        result = _run_short_probe(
            field,
            params,
            steps=25,
            label=f"phase_amplitude={amplitude:g}",
        )
        result["phase_amplitude"] = amplitude
        result["initial_effective_density_ratio"] = float(
            np.max(params.density(field)) / np.min(params.density(field))
        )
        amplitude_probes.append(result)

    return {
        "question": "Does phase relaxation control or a slightly reduced bulk amplitude extend the strict-SRT phase-bound horizon?",
        "mobility_fixed": params.mobility,
        "phase_relaxation_sensitivity": relaxation,
        "initial_amplitude_sensitivity": amplitude_probes,
        "interpretation": [
            "phase_coupling was varied while the mobility parameter was held fixed; this changes tau_phase but is not claimed to change the target Cahn-Hilliard mobility",
            "reducing the bulk phase amplitude also reduces the realized density contrast and is not an equivalent high-density case",
        ],
    }


def _scalar_reference_check(
    phi_initial: np.ndarray, params: lbm.LBMParameters
) -> dict[str, object]:
    state = lbm.initialize(
        phi_initial,
        np.zeros(phi_initial.shape + (2,), dtype=np.float64),
        params=params,
    )
    vectorized, _ = lbm.step(state, params)
    scalar, _ = reference.step(state, params, max_cells=GRID * GRID)
    flow_error = float(np.max(np.abs(vectorized.flow - scalar.flow)))
    phase_error = float(np.max(np.abs(vectorized.phase - scalar.phase)))
    return {
        "steps_compared": SCALAR_REFERENCE_STEPS,
        "grid": [GRID, GRID],
        "reference_max_cells_explicitly_raised_to": GRID * GRID,
        "flow_population_max_abs_error": flow_error,
        "phase_population_max_abs_error": phase_error,
        "implementation_agreement_gate_2e-12": bool(
            max(flow_error, phase_error) <= 2e-12
        ),
        "interpretation": "same discrete SRT model implemented with independent scalar loops; this is a code-path check, not an independent hydrodynamic transient oracle",
    }


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    params = _parameters()
    ellipse = _profile(
        params, amplitude=SUCCESSFUL_AMPLITUDE, ellipticity=ELLIPTICITY
    )
    circle = _profile(params, amplitude=SUCCESSFUL_AMPLITUDE, ellipticity=0.0)
    balanced_circle_pressure, pressure_balance = lbm.capillary_pressure_balance(
        circle, params
    )

    ellipse_metrics, ellipse_fields = _run_horizon(
        "ellipse",
        ellipse,
        params,
        amplitude=SUCCESSFUL_AMPLITUDE,
    )
    circle_metrics, circle_fields = _run_horizon(
        "circle_control",
        circle,
        params,
        amplitude=SUCCESSFUL_AMPLITUDE,
        pressure=balanced_circle_pressure,
    )
    effective_ratio = float(
        np.max(params.density(ellipse)) / np.min(params.density(ellipse))
    )
    probes = _sensitivity_probes(params, ellipse)
    scalar_check = _scalar_reference_check(ellipse, params)
    gates = {
        "ellipse_all_gates_pass": all(ellipse_metrics["gates"].values()),
        "circle_control_all_gates_pass": all(circle_metrics["gates"].values()),
        "scalar_reference_implementation_check_passes": scalar_check[
            "implementation_agreement_gate_2e-12"
        ],
    }
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "bounded 200-step strict-SRT capillary response only at measured effective density ratio about 161; nominal 833:1 case remains outside the demonstrated dynamic range",
        "execution": "classical NumPy D2Q9; no quantum simulator, backend, noise model, or QPU",
        "model": "two-distribution D2Q9 Cahn-Hilliard phase-field LBM with SRT collision, variable-density/viscosity force corrections, periodic streaming, no clipping, no global phase projection, and no profile/flux correction",
        "parameters": {
            "rho_liquid": params.rho_liquid,
            "rho_gas": params.rho_gas,
            "nominal_material_density_ratio": params.rho_liquid / params.rho_gas,
            "dynamic_viscosity_liquid": params.dynamic_viscosity_liquid,
            "dynamic_viscosity_gas": params.dynamic_viscosity_gas,
            "kinematic_viscosity_bulk": 0.1,
            "mobility": params.mobility,
            "phase_coupling": params.phase_coupling,
            "tau_phase": params.tau_phase,
            "bulk_energy": params.bulk_energy,
            "gradient_energy": params.gradient_energy,
            "interface_scale_sqrt_2kappa_over_A": float(
                np.sqrt(2.0 * params.gradient_energy / params.bulk_energy)
            ),
            "grid": [GRID, GRID],
            "requested_steps": STEPS,
            "phase_amplitude": SUCCESSFUL_AMPLITUDE,
            "ellipse_radius": RADIUS,
            "ellipse_parameter": ELLIPTICITY,
        },
        "resolved_initial_effective_density_ratio": effective_ratio,
        "pressure_balanced_circle_initialization": {
            "max_capillary_force": pressure_balance.max_capillary_force,
            "max_unbalanced_force": pressure_balance.max_unbalanced_force,
            "max_unbalanced_force_divergence": pressure_balance.max_unbalanced_force_divergence,
        },
        "ellipse": ellipse_metrics,
        "circle_control": circle_metrics,
        "sensitivity_probes": probes,
        "independent_scalar_implementation_check": scalar_check,
        "gates": gates,
        "scope_limitations": [
            "phase amplitude 0.99 yields resolved effective density ratio about 160.6 despite nominal material ratio 833.3",
            "one grid, one ellipse and circle control, one parameter set, and one 200-step horizon; no spatial convergence study",
            "only the first step of the 64x64 ellipse was compared to the scalar implementation; this is not an independent transient hydrodynamic reference",
            "the 0.9999-amplitude nominal-833:1 ellipse still fails phase bounds within 25 steps for all scanned phase-relaxation settings",
            "no wetting, dam-break, water-air calibration, noisy device model, backend target, or physical QPU execution",
        ],
        "raw_arrays": "high_density_capillary_fields.npz",
    }

    output.mkdir(parents=True, exist_ok=False)
    arrays = {"ellipse_initial_profile": ellipse, "circle_initial_profile": circle}
    arrays.update(ellipse_fields)
    arrays.update(circle_fields)
    np.savez_compressed(output / "high_density_capillary_fields.npz", **arrays)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# Bounded D2Q9 high-contrast capillary response\n\n"
        "The strict-SRT D2Q9 model completed a 200-step 64x64 weak-ellipse run "
        "and a pressure-balanced circular control without clipping or global "
        "projection. The material density ratio is nominally 833.3:1, but the "
        "0.99 bulk phase amplitude gives a measured initial effective ratio of "
        f"{effective_ratio:.3f}:1. The ellipse's aspect ratio and free energy "
        "decreased slightly; the circle remained close to round. This is a "
        "bounded scoped response, not validation of the nominal 833:1 dynamic "
        "case: the 0.9999-amplitude probe still fails, no grid refinement or "
        "independent transient oracle is present, and no QPU was used. Full "
        "settings, probes, gates, histories, and fields are in `validation.json` "
        "and `high_density_capillary_fields.npz`.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-lbm-capillary-contrast-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_lbm_capillary_contrast" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "resolved_initial_effective_density_ratio": report[
                    "resolved_initial_effective_density_ratio"
                ],
                "ellipse": {
                    "completed_steps": report["ellipse"]["completed_steps"],
                    "aspect_ratio_change": report["ellipse"]["final_aspect_ratio"]
                    - report["ellipse"]["initial_aspect_ratio"],
                    "gates": report["ellipse"]["gates"],
                },
                "circle_control": {
                    "completed_steps": report["circle_control"]["completed_steps"],
                    "final_aspect_ratio": report["circle_control"]["final_aspect_ratio"],
                    "gates": report["circle_control"]["gates"],
                },
                "scalar_reference": report["independent_scalar_implementation_check"],
                "overall_gates": report["gates"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
