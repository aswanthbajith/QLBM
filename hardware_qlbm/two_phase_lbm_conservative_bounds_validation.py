"""Validate the optional mass-conservative phase-bounds policy.

The production L2 projection is checked against an independent scalar-loop
reference on 4x4, then exercised in 64x64 high-density capillary-relaxation
runs. The 64x64 trajectories are physical-model diagnostics, not a proof of
continuum convergence or hardware execution.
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
AMPLITUDE = 0.9999
BASE_BULK_ENERGY = 0.01
BASE_GRADIENT_ENERGY = 0.0325
RHO_LIQUID = 1.0
RHO_GAS = 1.2 / 1000.0
MOBILITY = 1e-6
STEPS = 100
LARGE_GRID_REFERENCE_STEPS = 20
LARGE_GRID_REFERENCE_TOLERANCE = 1e-10
CASES = (
    {"label": "sigma_0p1_nu_0p1", "free_energy_scale": 0.1, "kinematic_viscosity": 0.1},
    {"label": "sigma_0p03_nu_0p1", "free_energy_scale": 0.03, "kinematic_viscosity": 0.1},
    {"label": "sigma_0p1_nu_0p3", "free_energy_scale": 0.1, "kinematic_viscosity": 0.3},
    {"label": "sigma_0p03_nu_0p3", "free_energy_scale": 0.03, "kinematic_viscosity": 0.3},
)


def _json_default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__} to JSON")


def _parameters(case: dict[str, float | str]) -> lbm.LBMParameters:
    scale = float(case["free_energy_scale"])
    viscosity = float(case["kinematic_viscosity"])
    return lbm.LBMParameters(
        rho_liquid=RHO_LIQUID,
        rho_gas=RHO_GAS,
        dynamic_viscosity_liquid=viscosity * RHO_LIQUID,
        dynamic_viscosity_gas=viscosity * RHO_GAS,
        mobility=MOBILITY,
        phase_coupling=10.0 * MOBILITY,
        bulk_energy=BASE_BULK_ENERGY * scale,
        gradient_energy=BASE_GRADIENT_ENERGY * scale,
        max_mach=0.2,
        phase_bounds_policy="mass_conservative_l2",
    )


def _initial_phase(
    shape: str,
    params: lbm.LBMParameters,
) -> np.ndarray:
    y, x = np.indices((GRID, GRID), dtype=np.float64)
    dx = (x - GRID / 2.0 + GRID / 2.0) % GRID - GRID / 2.0
    dy = (y - GRID / 2.0 + GRID / 2.0) % GRID - GRID / 2.0
    if shape == "ellipse":
        radius = np.sqrt(
            (dx / (1.0 + ELLIPTICITY)) ** 2
            + (dy / (1.0 - ELLIPTICITY)) ** 2
        )
    elif shape == "circle":
        radius = np.hypot(dx, dy)
    else:
        raise ValueError(f"unknown initial shape: {shape}")
    interface_scale = np.sqrt(2.0 * params.gradient_energy / params.bulk_energy)
    return AMPLITUDE * np.tanh((RADIUS - radius) / interface_scale)


def _aspect_ratio(phi: np.ndarray) -> float:
    ny, nx = phi.shape
    liquid_weight = 0.5 * (1.0 + phi)
    x = np.arange(nx, dtype=np.float64)
    y = np.arange(ny, dtype=np.float64)
    moment_x = np.sum(liquid_weight * np.exp(2j * np.pi * x[None, :] / nx))
    moment_y = np.sum(liquid_weight * np.exp(2j * np.pi * y[:, None] / ny))
    center_x = (np.angle(moment_x) * nx / (2.0 * np.pi)) % nx
    center_y = (np.angle(moment_y) * ny / (2.0 * np.pi)) % ny
    dx = (x[None, :] - center_x + nx / 2.0) % nx - nx / 2.0
    dy = (y[:, None] - center_y + ny / 2.0) % ny - ny / 2.0
    weight = np.maximum(phi, 0.0)
    covariance = np.asarray(
        (
            (np.sum(weight * dx * dx), np.sum(weight * dx * dy)),
            (np.sum(weight * dx * dy), np.sum(weight * dy * dy)),
        ),
        dtype=np.float64,
    ) / np.sum(weight)
    eigenvalues = np.linalg.eigvalsh(covariance)
    return float(np.sqrt(eigenvalues[-1] / eigenvalues[0]))


def _free_energy(phi: np.ndarray, params: lbm.LBMParameters) -> float:
    return lbm.phase_free_energy(phi, params)


def _run_capillary_case(
    shape: str,
    case: dict[str, float | str],
    *,
    scalar_reference_steps: int = 0,
) -> tuple[dict[str, object], dict[str, np.ndarray], dict[str, np.ndarray]]:
    params = _parameters(case)
    phi_initial = _initial_phase(shape, params)
    state = lbm.initialize(
        phi_initial,
        np.zeros(phi_initial.shape + (2,), dtype=np.float64),
        pressure=0.0,
        params=params,
    )
    scalar_reference_state = (
        lbm.LBMState(state.flow.copy(), state.phase.copy(), state.step)
        if scalar_reference_steps > 0
        else None
    )
    density_initial = params.density(phi_initial)
    momentum_initial = np.sum(
        density_initial[..., None] * np.zeros(phi_initial.shape + (2,)),
        axis=(0, 1),
    )
    energy_initial = _free_energy(phi_initial, params)
    aspect_initial = _aspect_ratio(phi_initial)
    projection_applied = np.zeros(STEPS, dtype=np.bool_)
    projection_max_abs = np.zeros(STEPS, dtype=np.float64)
    projection_l1 = np.zeros(STEPS, dtype=np.float64)
    phase_mass_error = np.zeros(STEPS, dtype=np.float64)
    mixture_mass_error = np.zeros(STEPS, dtype=np.float64)
    projection_mass_residual = np.zeros(STEPS, dtype=np.float64)
    projection_free_energy_change = np.zeros(STEPS, dtype=np.float64)
    max_mach = 0.0
    max_divergence = 0.0
    max_momentum_residual = 0.0
    failure: dict[str, object] | None = None
    scalar_reference_failure: dict[str, object] | None = None
    scalar_reference_phase_errors: list[float] = []
    scalar_reference_flow_errors: list[float] = []
    scalar_reference_projection_flags: list[bool] = []
    scalar_reference_projection_mismatches = 0
    scalar_reference_flow_step: np.ndarray | None = None
    scalar_reference_phase_step: np.ndarray | None = None

    for step_index in range(STEPS):
        try:
            state, diagnostics = lbm.step(state, params)
        except (ValueError, ArithmeticError) as exc:
            failure = {
                "attempted_step": step_index + 1,
                "last_completed_step": state.step,
                "exception_type": type(exc).__name__,
                "message": str(exc),
            }
            break
        if (
            scalar_reference_state is not None
            and step_index < scalar_reference_steps
            and scalar_reference_failure is None
        ):
            try:
                scalar_reference_state, scalar_diagnostics = reference.step(
                    scalar_reference_state,
                    params,
                    max_cells=GRID * GRID,
                )
            except (ValueError, ArithmeticError) as exc:
                scalar_reference_failure = {
                    "attempted_step": step_index + 1,
                    "last_completed_step": scalar_reference_state.step,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }
                scalar_reference_state = None
            else:
                scalar_reference_phase_errors.append(
                    float(np.max(np.abs(state.phase - scalar_reference_state.phase)))
                )
                scalar_reference_flow_errors.append(
                    float(np.max(np.abs(state.flow - scalar_reference_state.flow)))
                )
                scalar_reference_projection_mismatches += int(
                    diagnostics.phase_bounds_projection_applied
                    != scalar_diagnostics.phase_bounds_projection_applied
                )
                scalar_reference_projection_flags.append(
                    scalar_diagnostics.phase_bounds_projection_applied
                )
                if state.step != scalar_reference_state.step:
                    raise AssertionError(
                        "vectorized and scalar 64x64 cross-check step indices differ"
                    )
                if step_index + 1 == scalar_reference_steps:
                    scalar_reference_flow_step = state.flow.copy()
                    scalar_reference_phase_step = state.phase.copy()
        projection_applied[step_index] = diagnostics.phase_bounds_projection_applied
        projection_max_abs[step_index] = (
            diagnostics.phase_bounds_projection_max_abs_change
        )
        projection_l1[step_index] = diagnostics.phase_bounds_projection_l1_change
        phase_mass_error[step_index] = abs(
            diagnostics.order_parameter_after - diagnostics.order_parameter_before
        )
        mixture_mass_error[step_index] = abs(
            diagnostics.mixture_mass_after - diagnostics.mixture_mass_before
        )
        projection_mass_residual[step_index] = abs(
            diagnostics.phase_bounds_projection_mass_residual
        )
        projection_free_energy_change[step_index] = (
            diagnostics.phase_bounds_projection_free_energy_change
        )
        max_mach = max(max_mach, diagnostics.max_mach)
        max_divergence = max(max_divergence, diagnostics.max_divergence)
        max_momentum_residual = max(
            max_momentum_residual,
            float(np.max(np.abs(diagnostics.momentum_balance_residual))),
        )

    phi_final, pressure_final, velocity_final, _, _ = lbm.macros(state, params)
    density_final = params.density(phi_final)
    momentum_final = np.sum(
        density_final[..., None] * velocity_final, axis=(0, 1)
    )
    energy_final = _free_energy(phi_final, params)
    aspect_final = _aspect_ratio(phi_final)
    effective_density_ratio = float(
        np.max(density_initial) / np.min(density_initial)
    )
    phase_mass_total_error = float(np.sum(phi_final - phi_initial))
    mixture_mass_total_error = float(np.sum(density_final - density_initial))
    full_horizon = state.step == STEPS and failure is None
    gates = {
        "completed_full_horizon": full_horizon,
        "phase_stayed_in_bounds": bool(
            np.min(phi_final) >= -1.0 and np.max(phi_final) <= 1.0
        ),
        "phase_mass_error_below_1e-9": abs(phase_mass_total_error) < 1e-9,
        "mixture_mass_error_below_1e-9": abs(mixture_mass_total_error) < 1e-9,
        "low_mach_below_0p01": bool(max_mach < 0.01),
        "projection_was_used": bool(np.any(projection_applied)),
        "phase_projection_mass_residual_below_1e-9": float(
            np.max(projection_mass_residual)
        ) < 1e-9,
    }
    if shape == "ellipse":
        gates["aspect_ratio_decreased"] = aspect_final < aspect_initial
        gates["free_energy_decreased"] = energy_final < energy_initial
    else:
        gates["circular_control_remained_round"] = abs(aspect_final - aspect_initial) < 1e-8

    prefix = f"{shape}_{case['label']}"
    metrics: dict[str, object] = {
        "shape": shape,
        "label": case["label"],
        "density_ratio_nominal": RHO_LIQUID / RHO_GAS,
        "density_ratio_effective_initial": effective_density_ratio,
        "kinematic_viscosity": float(case["kinematic_viscosity"]),
        "free_energy_scale": float(case["free_energy_scale"]),
        "steps_requested": STEPS,
        "steps_completed": state.step,
        "failure": failure,
        "aspect_ratio_initial": aspect_initial,
        "aspect_ratio_final": aspect_final,
        "aspect_ratio_change": aspect_final - aspect_initial,
        "free_energy_initial": energy_initial,
        "free_energy_final": energy_final,
        "free_energy_change": energy_final - energy_initial,
        "phase_mass_total_error": phase_mass_total_error,
        "mixture_mass_total_error": mixture_mass_total_error,
        "global_momentum_change_max_abs": float(
            np.max(np.abs(momentum_final - momentum_initial))
        ),
        "maximum_step_momentum_residual": max_momentum_residual,
        "maximum_mach": max_mach,
        "maximum_divergence": max_divergence,
        "projection_applications": int(np.count_nonzero(projection_applied)),
        "maximum_projection_change": float(np.max(projection_max_abs)),
        "maximum_projection_l1_change": float(np.max(projection_l1)),
        "maximum_projection_mass_residual": float(
            np.max(projection_mass_residual)
        ),
        "cumulative_projection_free_energy_change": float(
            np.sum(projection_free_energy_change)
        ),
        "maximum_positive_projection_free_energy_change": float(
            max(0.0, float(np.max(projection_free_energy_change)))
        ),
        "phase_range_final": [float(np.min(phi_final)), float(np.max(phi_final))],
        "gates": gates,
    }
    if scalar_reference_steps > 0:
        reference_complete = (
            scalar_reference_failure is None
            and len(scalar_reference_phase_errors) == scalar_reference_steps
            and len(scalar_reference_flow_errors) == scalar_reference_steps
            and scalar_reference_state is not None
            and scalar_reference_flow_step is not None
            and scalar_reference_phase_step is not None
        )
        maximum_scalar_phase_error = (
            max(scalar_reference_phase_errors)
            if scalar_reference_phase_errors
            else None
        )
        maximum_scalar_flow_error = (
            max(scalar_reference_flow_errors)
            if scalar_reference_flow_errors
            else None
        )
        scalar_reference_passed = bool(
            reference_complete
            and scalar_reference_projection_mismatches == 0
            and maximum_scalar_phase_error is not None
            and maximum_scalar_phase_error <= LARGE_GRID_REFERENCE_TOLERANCE
            and maximum_scalar_flow_error is not None
            and maximum_scalar_flow_error <= LARGE_GRID_REFERENCE_TOLERANCE
        )
        large_reference_metrics: dict[str, object] = {
            "grid": [GRID, GRID],
            "requested_steps": scalar_reference_steps,
            "steps_compared": len(scalar_reference_phase_errors),
            "max_cells_override": GRID * GRID,
            "maximum_phase_population_difference": maximum_scalar_phase_error,
            "maximum_flow_population_difference": maximum_scalar_flow_error,
            "projection_activation_mismatches": scalar_reference_projection_mismatches,
            "projection_activations_in_scalar_reference": int(
                sum(scalar_reference_projection_flags)
            ),
            "tolerance": LARGE_GRID_REFERENCE_TOLERANCE,
            "failure": scalar_reference_failure,
            "passed": scalar_reference_passed,
            "execution": "vectorized NumPy D2Q9 step vs independent Python-loop collision/pull-stream and scalar-loop KKT projection; implementation cross-check only, same discrete model",
        }
        metrics["large_grid_scalar_reference"] = large_reference_metrics
        gates["large_grid_scalar_reference_passed"] = scalar_reference_passed

    arrays = {
        f"phi_initial_{prefix}": phi_initial,
        f"phi_final_{prefix}": phi_final,
        f"velocity_final_{prefix}": velocity_final,
        f"pressure_final_{prefix}": pressure_final,
        f"density_final_{prefix}": density_final,
    }
    traces = {
        f"projection_applied_{prefix}": projection_applied,
        f"projection_max_abs_{prefix}": projection_max_abs,
        f"projection_l1_{prefix}": projection_l1,
        f"projection_mass_residual_{prefix}": projection_mass_residual,
        f"projection_free_energy_change_{prefix}": projection_free_energy_change,
        f"phase_mass_error_{prefix}": phase_mass_error,
        f"mixture_mass_error_{prefix}": mixture_mass_error,
    }
    if scalar_reference_steps > 0:
        traces.update(
            {
                f"scalar_reference_phase_population_error_{prefix}": np.asarray(
                    scalar_reference_phase_errors, dtype=np.float64
                ),
                f"scalar_reference_flow_population_error_{prefix}": np.asarray(
                    scalar_reference_flow_errors, dtype=np.float64
                ),
                f"scalar_reference_projection_applied_{prefix}": np.asarray(
                    scalar_reference_projection_flags, dtype=np.bool_
                ),
            }
        )
        if scalar_reference_state is not None:
            arrays[f"scalar_reference_flow_step_{scalar_reference_steps}_{prefix}"] = (
                scalar_reference_state.flow
            )
            arrays[f"scalar_reference_phase_step_{scalar_reference_steps}_{prefix}"] = (
                scalar_reference_state.phase
            )
        if scalar_reference_flow_step is not None:
            arrays[f"vectorized_flow_step_{scalar_reference_steps}_{prefix}"] = (
                scalar_reference_flow_step
            )
        if scalar_reference_phase_step is not None:
            arrays[f"vectorized_phase_step_{scalar_reference_steps}_{prefix}"] = (
                scalar_reference_phase_step
            )
    return metrics, arrays, traces


def _reference_crosscheck() -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Ten-step 4x4 adversarial overshoot comparison with scalar reference."""
    params = lbm.LBMParameters(
        rho_liquid=RHO_LIQUID,
        rho_gas=RHO_GAS,
        dynamic_viscosity_liquid=0.1 * RHO_LIQUID,
        dynamic_viscosity_gas=0.1 * RHO_GAS,
        mobility=MOBILITY,
        phase_coupling=10.0 * MOBILITY,
        bulk_energy=BASE_BULK_ENERGY * 0.1,
        gradient_energy=BASE_GRADIENT_ENERGY * 0.1,
        phase_bounds_policy="mass_conservative_l2",
    )
    phi = np.full((4, 4), 0.99, dtype=np.float64)
    state = lbm.initialize(phi, np.zeros((4, 4, 2)), params=params)
    phase = state.phase.copy()
    phase[1, 1, 3] += 2.0
    phase[1, 1, 0] -= 2.0
    vectorized = lbm.LBMState(state.flow, phase)
    scalar = lbm.LBMState(state.flow.copy(), phase.copy())
    strict_rejected = False
    try:
        lbm.step(vectorized, lbm.LBMParameters(
            rho_liquid=RHO_LIQUID,
            rho_gas=RHO_GAS,
            dynamic_viscosity_liquid=0.1 * RHO_LIQUID,
            dynamic_viscosity_gas=0.1 * RHO_GAS,
            mobility=MOBILITY,
            phase_coupling=10.0 * MOBILITY,
            bulk_energy=BASE_BULK_ENERGY * 0.1,
            gradient_energy=BASE_GRADIENT_ENERGY * 0.1,
        ))
    except ValueError:
        strict_rejected = True

    phase_errors: list[float] = []
    flow_errors: list[float] = []
    projection_calls = 0
    phase_states = [vectorized.phase.copy()]
    flow_states = [vectorized.flow.copy()]
    scalar_phase_states = [scalar.phase.copy()]
    scalar_flow_states = [scalar.flow.copy()]
    for _ in range(10):
        vectorized, diagnostics = lbm.step(vectorized, params)
        scalar, scalar_diagnostics = reference.step(scalar, params)
        phase_errors.append(float(np.max(np.abs(vectorized.phase - scalar.phase))))
        flow_errors.append(float(np.max(np.abs(vectorized.flow - scalar.flow))))
        projection_calls += int(diagnostics.phase_bounds_projection_applied)
        if diagnostics.phase_bounds_projection_applied != scalar_diagnostics.phase_bounds_projection_applied:
            raise AssertionError("scalar and vectorized paths disagree on projection activation")
        phase_states.append(vectorized.phase.copy())
        flow_states.append(vectorized.flow.copy())
        scalar_phase_states.append(scalar.phase.copy())
        scalar_flow_states.append(scalar.flow.copy())

    metrics: dict[str, object] = {
        "grid": [4, 4],
        "steps": 10,
        "density_ratio_nominal": RHO_LIQUID / RHO_GAS,
        "strict_policy_rejected_initial_overshoot": strict_rejected,
        "projection_applications": projection_calls,
        "maximum_phase_population_difference": max(phase_errors),
        "maximum_flow_population_difference": max(flow_errors),
        "tolerance": 2e-12,
        "execution": "vectorized NumPy step vs independent scalar-loop collision/pull-stream and scalar-loop KKT projection",
    }
    if not strict_rejected:
        raise AssertionError("strict policy did not reject the constructed overshoot")
    if max(phase_errors) > 2e-12 or max(flow_errors) > 2e-12:
        raise AssertionError("bounded trajectory exceeded scalar-reference tolerance")
    if projection_calls == 0:
        raise AssertionError("adversarial reference trajectory did not activate projection")
    arrays = {
        "reference_phase_vectorized": np.stack(phase_states),
        "reference_phase_scalar": np.stack(scalar_phase_states),
        "reference_flow_vectorized": np.stack(flow_states),
        "reference_flow_scalar": np.stack(scalar_flow_states),
    }
    return metrics, arrays


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")

    capillary_metrics: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {}
    traces: dict[str, np.ndarray] = {}
    for case in CASES:
        scalar_steps = (
            LARGE_GRID_REFERENCE_STEPS
            if case["label"] == CASES[0]["label"]
            else 0
        )
        metrics, case_arrays, case_traces = _run_capillary_case(
            "ellipse", case, scalar_reference_steps=scalar_steps
        )
        capillary_metrics.append(metrics)
        arrays.update(case_arrays)
        traces.update(case_traces)

    circle_case = CASES[0]
    circle_metrics, circle_arrays, circle_traces = _run_capillary_case(
        "circle", circle_case
    )
    arrays.update(circle_arrays)
    traces.update(circle_traces)
    reference_metrics, reference_arrays = _reference_crosscheck()
    arrays.update(reference_arrays)
    arrays.update(traces)

    gates = {
        "all_high_density_ellipses_completed_100_steps": all(
            bool(case["gates"]["completed_full_horizon"])
            for case in capillary_metrics
        ),
        "all_high_density_ellipses_remained_bounded": all(
            bool(case["gates"]["phase_stayed_in_bounds"])
            for case in capillary_metrics
        ),
        "all_high_density_ellipses_decreased_aspect_and_energy": all(
            bool(case["gates"].get("aspect_ratio_decreased", False))
            and bool(case["gates"].get("free_energy_decreased", False))
            for case in capillary_metrics
        ),
        "circular_control_remained_round": bool(
            circle_metrics["gates"]["circular_control_remained_round"]
        ),
        "independent_scalar_reference_crosscheck_passed": (
            float(reference_metrics["maximum_phase_population_difference"]) <= 2e-12
            and float(reference_metrics["maximum_flow_population_difference"]) <= 2e-12
        ),
        "large_grid_scalar_implementation_crosscheck_passed": bool(
            capillary_metrics[0]["large_grid_scalar_reference"]["passed"]
        ),
    }
    passed = all(gates.values())
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "conservative_phase_bounds_capillary_fields.npz",
        **arrays,
    )
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            "mass-conservative phase projection and scalar implementation checks passed; hydrodynamic validation remains exploratory"
            if passed
            else "one or more mass-conservative phase projection or implementation-check gates failed"
        ),
        "execution": "classical NumPy SRT D2Q9 plus a global classical mass-constrained L2 phase projection; no quantum simulator, QPU, or physical measurement",
        "projection_model": {
            "objective": "minimize 0.5*sum((phi_projected-phi_streamed)^2) subject to lower<=phi_projected<=upper and sum(phi_projected)=target phase mass; adaptive inward roundoff margin is at most 1e-12",
            "kkt_form": "phi_projected=clip(phi_streamed-lambda,lower,upper), with lambda chosen by scalar bisection",
            "population_reanchoring": "add D2Q9 weights times local phase correction, preserving zeroth correction and zero first moment; correct only floating residual in the rest population",
            "local_or_global": "global; one Lagrange multiplier couples all cells",
            "iterations_when_applied": 64,
            "status": "optional post-stream classical stabilization; default solver policy remains strict rejection",
        },
        "capillary_model": {
            "grid": [GRID, GRID],
            "steps": STEPS,
            "nominal_density_ratio": RHO_LIQUID / RHO_GAS,
            "initial_effective_density_ratio": capillary_metrics[0]["density_ratio_effective_initial"],
            "initial_phase_amplitude": AMPLITUDE,
            "ellipse_radius": RADIUS,
            "ellipticity_parameter": ELLIPTICITY,
            "mobility": MOBILITY,
            "cases": capillary_metrics,
            "circular_control": circle_metrics,
        },
        "independent_reference": reference_metrics,
        "large_grid_scalar_implementation_crosscheck": capillary_metrics[0][
            "large_grid_scalar_reference"
        ],
        "gates": gates,
        "scope_limitations": [
            "one grid, one ellipse and one circular control; no spatial or temporal convergence study",
            "density and viscosity scales are exploratory lattice parameters, not water-air calibration",
            "the global projection is nonlocal classical work and changes local phase populations; its added error and computational cost must be included in any hybrid/QPU resource analysis",
            "the independent scalar implementation matches a 20-step 64x64 segment for one case; it implements the same discrete model and is not an independent hydrodynamic/continuum oracle",
            "no wetting, dam-break, device noise, backend-target synthesis, QPU job, or physical measurement",
        ],
        "raw_arrays": "conservative_phase_bounds_capillary_fields.npz",
    }
    (output / "validation.json").write_text(
        json.dumps(report, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    readme_lines = [
        "# Mass-conservative phase-bounds projection validation",
        "",
        "The report checks the optional `mass_conservative_l2` policy. A 64-iteration global KKT solve constrains the streamed order parameter and preserves phase mass; D2Q9 weights reanchor the populations. This is a nonlocal classical stabilization, and strict rejection remains the default.",
        "",
        "## Recorded high-density capillary cases",
        "",
        "| Case | Projection calls | Aspect-ratio change | Free-energy change | Projection energy contribution | Maximum point correction |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case in capillary_metrics:
        readme_lines.append(
            "| `{label}` | {calls}/100 | {aspect:.3e} | {energy:.3e} | {projection_energy:.3e} | {correction:.3e} |".format(
                label=case["label"],
                calls=case["projection_applications"],
                aspect=case["aspect_ratio_change"],
                energy=case["free_energy_change"],
                projection_energy=case["cumulative_projection_free_energy_change"],
                correction=case["maximum_projection_change"],
            )
        )
    large_reference = capillary_metrics[0]["large_grid_scalar_reference"]
    readme_lines.extend(
        [
            "",
            "The equal-area circle changed aspect ratio by {circle_aspect:.3e} and used the projection {circle_calls} times. The independent ten-step 4x4 scalar-loop comparison has maximum phase-population error {phase_error:.3e} and flow-population error {flow_error:.3e}. It checks implementation consistency only; it is not an oracle for the 64x64 trajectories.".format(
                circle_aspect=circle_metrics["aspect_ratio_change"],
                circle_calls=circle_metrics["projection_applications"],
                phase_error=reference_metrics["maximum_phase_population_difference"],
                flow_error=reference_metrics["maximum_flow_population_difference"],
            ),
            "",
            "A 20-step 64x64 segment of the first ellipse case also matches the explicit Python-loop implementation within {phase_error:.3e} for phase populations and {flow_error:.3e} for flow populations; the scalar path activated projection {projection_calls} times. This checks two implementations of the same discrete model, not hydrodynamic accuracy.".format(
                phase_error=large_reference["maximum_phase_population_difference"],
                flow_error=large_reference["maximum_flow_population_difference"],
                projection_calls=large_reference[
                    "projection_activations_in_scalar_reference"
                ],
            ),
            "",
            "The 64x64 capillary response remains exploratory and has no independent continuum transient or convergence study. No simulator, QPU, or physical measurement was used. See `validation.json` for limitations and `conservative_phase_bounds_capillary_fields.npz` for fields and per-step traces.",
        ]
    )
    (output / "README.md").write_text(
        "\n".join(readme_lines) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-lbm-conservative-bounds-%Y%m%dT%H%M%SZ"
    )
    output = (
        ROOT
        / "increment_results"
        / "two_phase_lbm_conservative_bounds"
        / stamp
    )
    report = run(output)
    print(json.dumps({
        "output": str(output),
        "status": report["status"],
        "gates": report["gates"],
        "ellipse_cases": [
            {
                "label": case["label"],
                "steps_completed": case["steps_completed"],
                "aspect_ratio_change": case["aspect_ratio_change"],
                "free_energy_change": case["free_energy_change"],
                "projection_applications": case["projection_applications"],
                "maximum_projection_change": case["maximum_projection_change"],
                "phase_mass_total_error": case["phase_mass_total_error"],
                "maximum_mach": case["maximum_mach"],
            }
            for case in report["capillary_model"]["cases"]
        ],
        "circle_control": {
            "aspect_ratio_change": report["capillary_model"]["circular_control"]["aspect_ratio_change"],
            "free_energy_change": report["capillary_model"]["circular_control"]["free_energy_change"],
        },
        "reference_crosscheck": report["independent_reference"],
        "large_grid_scalar_implementation_crosscheck": report[
            "large_grid_scalar_implementation_crosscheck"
        ],
    }, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
