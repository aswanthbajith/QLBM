"""Coupled D2Q9 test: translate a pressure-balanced drop without imposed flow."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm


ROOT = Path(__file__).resolve().parent
GRID_SIZE = 64
DROP_RADIUS = 12.0
INTERFACE_SCALE = np.sqrt(2.0 * 0.0325 / 0.01)
BASE_INITIAL_SPEED = 0.05
STEPS = 20
RELATIVE_MOMENTUM_TOLERANCE = 1e-8
CASE_SPECS = (
    ("equal_density", 1.0, 1.0, 0.99, 1e-4, BASE_INITIAL_SPEED),
    ("high_density_ratio_speed_0p01", 1000.0, 1.2, 0.9999, 1e-4, 0.01),
    ("high_density_ratio_speed_0p025", 1000.0, 1.2, 0.9999, 1e-4, 0.025),
    ("high_density_ratio", 1000.0, 1.2, 0.9999, 1e-4, BASE_INITIAL_SPEED),
    ("high_density_ratio_speed_0p1", 1000.0, 1.2, 0.9999, 1e-4, 0.1),
    ("high_density_ratio_low_mobility", 1000.0, 1.2, 0.9999, 1e-5, BASE_INITIAL_SPEED),
    ("high_density_ratio_high_mobility", 1000.0, 1.2, 0.9999, 1e-3, BASE_INITIAL_SPEED),
    ("high_density_ratio_surface_tension_0p1", 1000.0, 1.2, 0.9999, 1e-4, BASE_INITIAL_SPEED, 0.1),
    ("high_density_ratio_surface_tension_10", 1000.0, 1.2, 0.9999, 1e-4, BASE_INITIAL_SPEED, 10.0),
)


def _parameters(
    rho_liquid: float,
    rho_gas: float,
    mobility: float,
    surface_tension_scale: float = 1.0,
) -> lbm.LBMParameters:
    return lbm.LBMParameters(
        rho_liquid=rho_liquid,
        rho_gas=rho_gas,
        dynamic_viscosity_liquid=0.1 * rho_liquid,
        dynamic_viscosity_gas=0.1 * rho_gas,
        mobility=mobility,
        phase_coupling=10.0 * mobility,
        bulk_energy=0.01 * surface_tension_scale,
        gradient_energy=0.0325 * surface_tension_scale,
        max_mach=0.2,
    )


def _center_of_phase(phi: np.ndarray) -> tuple[float, float]:
    """Periodic center from the first circular moment of liquid volume fraction."""
    ny, nx = phi.shape
    alpha = 0.5 * (1.0 + phi)
    x = np.arange(nx, dtype=np.float64)
    y = np.arange(ny, dtype=np.float64)
    x_moment = np.sum(alpha * np.exp(2j * np.pi * x[None, :] / nx))
    y_moment = np.sum(alpha * np.exp(2j * np.pi * y[:, None] / ny))
    if abs(x_moment) <= 1e-14 or abs(y_moment) <= 1e-14:
        raise ArithmeticError("phase field has no resolvable periodic center")
    center_x = float((np.angle(x_moment) * nx / (2.0 * np.pi)) % nx)
    center_y = float((np.angle(y_moment) * ny / (2.0 * np.pi)) % ny)
    return center_x, center_y


def _periodic_distance(
    x: np.ndarray, y: np.ndarray, center_x: float, center_y: float
) -> np.ndarray:
    dx = (x - center_x + GRID_SIZE / 2.0) % GRID_SIZE - GRID_SIZE / 2.0
    dy = (y - center_y + GRID_SIZE / 2.0) % GRID_SIZE - GRID_SIZE / 2.0
    return np.sqrt(dx * dx + dy * dy)


def _analytic_profile(
    center_x: float, center_y: float, amplitude: float
) -> np.ndarray:
    y, x = np.indices((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    radius = _periodic_distance(x, y, center_x, center_y)
    return amplitude * np.tanh((DROP_RADIUS - radius) / INTERFACE_SCALE)


def _periodic_displacement(after: float, before: float, length: int) -> float:
    return float((after - before + length / 2.0) % length - length / 2.0)


def _run_case(
    name: str,
    rho_liquid: float,
    rho_gas: float,
    amplitude: float,
    mobility: float,
    initial_speed: float,
    surface_tension_scale: float = 1.0,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    params = _parameters(rho_liquid, rho_gas, mobility, surface_tension_scale)
    center_initial = (GRID_SIZE / 2.0, GRID_SIZE / 2.0)
    phi_initial = _analytic_profile(*center_initial, amplitude)
    pressure_initial, pressure_balance = lbm.capillary_pressure_balance(
        phi_initial, params
    )
    initial_velocity = (initial_speed, 0.0)
    velocity_initial = np.broadcast_to(
        np.asarray(initial_velocity, dtype=np.float64),
        phi_initial.shape + (2,),
    ).copy()
    state = lbm.initialize(
        phi_initial, velocity_initial, pressure=pressure_initial, params=params
    )
    initial_flow = state.flow.copy()
    phi0, _, u0, _, _ = lbm.macros(state, params)
    if float(np.max(np.abs(u0 - velocity_initial))) > 2e-13:
        raise AssertionError("initialization did not recover the requested uniform flow")
    density0 = params.density(phi0)
    momentum_initial = np.sum(density0[..., None] * u0, axis=(0, 1))
    maximum_speed = 0.0
    maximum_mach = 0.0
    maximum_divergence = 0.0
    maximum_step_phase_mass_error = 0.0
    maximum_step_mixture_mass_error = 0.0
    for _ in range(STEPS):
        state, diagnostics = lbm.step(state, params)
        maximum_speed = max(maximum_speed, diagnostics.max_speed)
        maximum_mach = max(maximum_mach, diagnostics.max_mach)
        maximum_divergence = max(maximum_divergence, diagnostics.max_divergence)
        maximum_step_phase_mass_error = max(
            maximum_step_phase_mass_error,
            abs(diagnostics.order_parameter_after - diagnostics.order_parameter_before),
        )
        maximum_step_mixture_mass_error = max(
            maximum_step_mixture_mass_error,
            abs(diagnostics.mixture_mass_after - diagnostics.mixture_mass_before),
        )

    phi_final, pressure_final, velocity_final, _, _ = lbm.macros(state, params)
    density_final = params.density(phi_final)
    momentum_final = np.sum(density_final[..., None] * velocity_final, axis=(0, 1))
    population_first_moment_initial = np.sum(
        np.einsum("...i,id->...d", initial_flow, lbm.C), axis=(0, 1)
    )
    population_first_moment_final = np.sum(
        np.einsum("...i,id->...d", state.flow, lbm.C), axis=(0, 1)
    )
    population_first_moment_change = (
        population_first_moment_final - population_first_moment_initial
    )
    center_final = _center_of_phase(phi_final)
    shift_x = _periodic_displacement(center_final[0], center_initial[0], GRID_SIZE)
    shift_y = _periodic_displacement(center_final[1], center_initial[1], GRID_SIZE)
    expected_shift = (initial_velocity[0] * STEPS, initial_velocity[1] * STEPS)
    expected_phi = _analytic_profile(
        center_initial[0] + expected_shift[0],
        center_initial[1] + expected_shift[1],
        amplitude,
    )
    expected_velocity = np.asarray(initial_velocity, dtype=np.float64)
    velocity_error = velocity_final - expected_velocity
    profile_error = phi_final - expected_phi
    maximum_profile_error = float(np.max(np.abs(profile_error)))
    rms_profile_error = float(np.sqrt(np.mean(profile_error * profile_error)))
    phase_mass_error = float(np.sum(phi_final) - np.sum(phi_initial))
    mean_velocity = np.mean(velocity_final, axis=(0, 1))
    max_velocity_nonuniformity = float(
        np.max(np.abs(velocity_final - mean_velocity))
    )
    mean_velocity_error = float(np.max(np.abs(mean_velocity - expected_velocity)))
    momentum_change = momentum_final - momentum_initial
    momentum_error = float(np.max(np.abs(momentum_change)))
    relative_momentum_error = momentum_error / max(
        1.0, float(np.max(np.abs(momentum_initial)))
    )

    gates: dict[str, bool] = {
        "phase_field_bounded": bool(np.min(phi_final) >= -1.0 and np.max(phi_final) <= 1.0),
        "phase_mass_conserved": bool(abs(phase_mass_error) <= 1e-8),
        "drop_translation_within_0.05_lattice_units": bool(
            abs(shift_x - expected_shift[0]) <= 0.05
            and abs(shift_y - expected_shift[1]) <= 0.05
        ),
        "profile_max_error_below_0.05": bool(maximum_profile_error <= 0.05),
        "mean_velocity_error_below_1e-3": bool(mean_velocity_error <= 1e-3),
        "relative_global_momentum_error_below_1e-8": bool(
            relative_momentum_error <= RELATIVE_MOMENTUM_TOLERANCE
        ),
        "low_mach_below_0.2": bool(maximum_mach <= params.max_mach),
    }
    report: dict[str, object] = {
        "case": name,
        "nominal_density_ratio": rho_liquid / rho_gas,
        "mobility": mobility,
        "phase_relaxation_time": params.tau_phase,
        "surface_tension_scale": surface_tension_scale,
        "resolved_density_ratio_initial": float(
            np.max(params.density(phi0)) / np.min(params.density(phi0))
        ),
        "resolved_density_ratio_final": float(
            np.max(density_final) / np.min(density_final)
        ),
        "phase_amplitude": amplitude,
        "initial_center": list(center_initial),
        "measured_final_center": list(center_final),
        "expected_translation": list(expected_shift),
        "measured_translation": [shift_x, shift_y],
        "translation_error": [shift_x - expected_shift[0], shift_y - expected_shift[1]],
        "initial_velocity": list(initial_velocity),
        "mean_final_velocity": mean_velocity.tolist(),
        "mean_velocity_error": mean_velocity_error,
        "maximum_velocity_nonuniformity": max_velocity_nonuniformity,
        "maximum_speed": maximum_speed,
        "maximum_mach": maximum_mach,
        "maximum_divergence": maximum_divergence,
        "maximum_step_phase_mass_error": maximum_step_phase_mass_error,
        "maximum_step_mixture_mass_error": maximum_step_mixture_mass_error,
        "total_phase_mass_error": phase_mass_error,
        "total_mixture_mass_error": float(np.sum(density_final) - np.sum(density0)),
        "initial_global_momentum": momentum_initial.tolist(),
        "final_global_momentum": momentum_final.tolist(),
        "global_momentum_change": momentum_change.tolist(),
        "maximum_absolute_global_momentum_error": momentum_error,
        "relative_global_momentum_error": relative_momentum_error,
        "relative_momentum_gate_tolerance": RELATIVE_MOMENTUM_TOLERANCE,
        "flow_population_first_moment_initial": population_first_moment_initial.tolist(),
        "flow_population_first_moment_final": population_first_moment_final.tolist(),
        "flow_population_first_moment_change": population_first_moment_change.tolist(),
        "flow_population_first_moment_semantics": "velocity moment; not physical mixture momentum rho*u",
        "final_phase_range": [float(np.min(phi_final)), float(np.max(phi_final))],
        "maximum_profile_error_vs_translated_tanh": maximum_profile_error,
        "rms_profile_error_vs_translated_tanh": rms_profile_error,
        "initial_pressure_balance": pressure_balance.__dict__,
        "gates": gates,
    }
    arrays = {
        f"{name}_phi_initial": phi_initial,
        f"{name}_flow_initial": initial_flow,
        f"{name}_initial_pressure": pressure_initial,
        f"{name}_phi_final": phi_final,
        f"{name}_expected_phi": expected_phi,
        f"{name}_flow_final": state.flow,
        f"{name}_final_pressure": pressure_final,
        f"{name}_final_velocity": velocity_final,
    }
    return report, arrays


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    cases: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {}
    for spec in CASE_SPECS:
        case, case_arrays = _run_case(*spec)
        cases.append(case)
        arrays.update(case_arrays)
    gates_passed = all(
        bool(gate)
        for case in cases
        for gate in case["gates"].values()  # type: ignore[union-attr]
    )
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "all declared gates passed" if gates_passed else "one or more declared gates failed",
        "execution": "classical NumPy two-distribution SRT LBM; no quantum circuit, simulator, or QPU",
        "grid": [GRID_SIZE, GRID_SIZE],
        "steps": STEPS,
        "drop_radius": DROP_RADIUS,
        "interface_scale": INTERFACE_SCALE,
        "case_speeds": sorted({float(spec[5]) for spec in CASE_SPECS}),
        "case_surface_tension_scales": sorted(
            {float(spec[6]) if len(spec) > 6 else 1.0 for spec in CASE_SPECS}
        ),
        "cases": cases,
        "limitations": [
            "uniform translation tests only; no capillary-driven flow or wall benchmark",
            "one grid spacing and one velocity; no convergence study",
            "the analytic translating-drop profile is an independent continuum reference",
            "no physical hardware execution",
        ],
        "raw_arrays": "drop_translation_fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "drop_translation_fields.npz", **arrays)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# Coupled D2Q9 translating-drop check\n\n"
        "Pressure-balanced circular drops, at equal density and at a resolved "
        "density ratio near 800, are initialized with spatially uniform velocity "
        "and then evolved without resetting the flow. The report compares their "
        "periodic centers and final phase fields against analytic uniformly "
        "translated tanh profiles, and records mass, momentum, Mach, and velocity "
        "uniformity, including a relative total-momentum gate. This is a "
        "uniform-translation benchmark at one grid spacing. High-density cases "
        "sweep speed, phase mobility, and surface tension. The surface-tension "
        "sweep scales both free-energy coefficients together so interface width "
        "stays fixed; "
        "it does not validate capillary-driven flow, wall behavior, or physical QPU execution.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-lbm-drop-translation-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_lbm_drop_translation" / stamp
    report = run(output)
    print(json.dumps({"output": str(output), **report}, indent=2))


if __name__ == "__main__":
    main()
