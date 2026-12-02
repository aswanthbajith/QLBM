"""Radius-sweep Laplace-pressure check for the periodic kinetic D2Q9 model."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm


ROOT = Path(__file__).resolve().parent
GRID_SIZE = 64
DROP_RADII = (10.0, 12.0, 14.0, 16.0, 18.0)
AMPLITUDE = 0.99
STEPS = 200
CHECKPOINTS = (50, 100, 150, 200)


def parameters() -> lbm.LBMParameters:
    return lbm.LBMParameters(
        rho_liquid=1.0,
        rho_gas=1.0,
        dynamic_viscosity_liquid=0.1,
        dynamic_viscosity_gas=0.1,
        mobility=1e-4,
        phase_coupling=1e-3,
        bulk_energy=0.01,
        gradient_energy=0.0325,
        max_mach=0.2,
    )


def discrete_planar_tension(params: lbm.LBMParameters) -> float:
    x = np.arange(GRID_SIZE, dtype=np.float64)
    interface_scale = np.sqrt(
        2.0 * params.gradient_energy / params.bulk_energy
    )
    profile = AMPLITUDE * np.tanh(
        (GRID_SIZE / (2.0 * np.pi * interface_scale))
        * np.cos(2.0 * np.pi * x / GRID_SIZE)
    )
    field = np.broadcast_to(profile, (GRID_SIZE, GRID_SIZE)).copy()
    gradient = lbm.gradient(field)
    # There are two interfaces in the periodic slab.
    return float(
        params.gradient_energy * np.sum(gradient[0, :, 0] ** 2) / 2.0
    )


def _simulate_radius(
    radius: float,
    radial_distance: np.ndarray,
    interface_scale: float,
    params: lbm.LBMParameters,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    phi_initial = AMPLITUDE * np.tanh(
        (radius - radial_distance) / interface_scale
    )
    velocity_initial = np.zeros(phi_initial.shape + (2,), dtype=np.float64)
    pressure_initial, pressure_balance = lbm.capillary_pressure_balance(
        phi_initial, params
    )
    state = lbm.initialize(
        phi_initial, velocity_initial, pressure=pressure_initial, params=params
    )
    initial_velocity = lbm.macros(state, params)[2]
    if float(np.max(np.abs(initial_velocity))) > 2e-14:
        raise AssertionError("pressure initialization did not start at rest")

    inside = radial_distance < radius - 3.0 * interface_scale
    outside = radial_distance > radius + 3.0 * interface_scale
    if not np.any(inside) or not np.any(outside):
        raise AssertionError(f"R={radius} has no bulk pressure samples")

    pressure_history: list[dict[str, float]] = []
    max_speed = 0.0
    max_mach = 0.0
    max_step_mass_error = 0.0
    for step_index in range(1, STEPS + 1):
        state, diagnostics = lbm.step(state, params)
        max_speed = max(max_speed, diagnostics.max_speed)
        max_mach = max(max_mach, diagnostics.max_mach)
        max_step_mass_error = max(
            max_step_mass_error,
            abs(
                diagnostics.order_parameter_after
                - diagnostics.order_parameter_before
            ),
        )
        if step_index in CHECKPOINTS:
            phi, pressure, velocity, _, _ = lbm.macros(state, params)
            pressure_history.append(
                {
                    "step": float(step_index),
                    "jump_inside_minus_outside": float(
                        np.mean(pressure[inside]) - np.mean(pressure[outside])
                    ),
                    "max_speed": float(np.max(np.linalg.norm(velocity, axis=-1))),
                    "minimum_phi": float(np.min(phi)),
                    "maximum_phi": float(np.max(phi)),
                }
            )

    phi_final, pressure_final, velocity_final, _, force_final = lbm.macros(
        state, params
    )
    pressure_jump = float(
        np.mean(pressure_final[inside]) - np.mean(pressure_final[outside])
    )
    phase_mass_error = float(np.sum(phi_final) - np.sum(phi_initial))
    tail = [
        item["jump_inside_minus_outside"]
        for item in pressure_history
        if item["step"] >= 50.0
    ]
    tail_spread = float((max(tail) - min(tail)) / abs(np.mean(tail)))
    metrics: dict[str, object] = {
        "radius": radius,
        "interface_width_scale": interface_scale,
        "radius_over_interface_scale": radius / interface_scale,
        "steps": STEPS,
        "pressure_jump_inside_minus_outside": pressure_jump,
        "discrete_planar_sigma_over_radius": None,
        "relative_error_to_discrete_sigma_over_radius": None,
        "late_pressure_jump_relative_spread": tail_spread,
        "maximum_speed": max_speed,
        "maximum_mach": max_mach,
        "maximum_per_step_phase_mass_error": max_step_mass_error,
        "total_phase_mass_error": phase_mass_error,
        "final_phase_range": [float(np.min(phi_final)), float(np.max(phi_final))],
        "initial_pressure_balance": pressure_balance.__dict__,
        "pressure_history": pressure_history,
    }
    arrays = {
        f"phi_initial_R{int(radius)}": phi_initial,
        f"pressure_initial_R{int(radius)}": pressure_initial,
        f"phi_final_R{int(radius)}": phi_final,
        f"pressure_final_R{int(radius)}": pressure_final,
        f"velocity_final_R{int(radius)}": velocity_final,
        f"force_final_R{int(radius)}": force_final,
    }
    return metrics, arrays


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    params = parameters()
    y, x = np.indices((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    x -= GRID_SIZE // 2
    y -= GRID_SIZE // 2
    radial_distance = np.sqrt(x * x + y * y)
    interface_scale = np.sqrt(
        2.0 * params.gradient_energy / params.bulk_energy
    )
    sigma = discrete_planar_tension(params)

    cases: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {"radial_distance": radial_distance}
    for radius in DROP_RADII:
        metrics, fields = _simulate_radius(
            radius, radial_distance, interface_scale, params
        )
        expected = sigma / radius
        actual = float(metrics["pressure_jump_inside_minus_outside"])
        relative_error = abs(actual - expected) / expected
        metrics["discrete_planar_sigma_over_radius"] = expected
        metrics["relative_error_to_discrete_sigma_over_radius"] = relative_error
        if relative_error > 0.05:
            raise AssertionError(
                f"R={radius} pressure error versus discrete sigma/R is {relative_error:.3%}"
            )
        phase_range = metrics["final_phase_range"]
        if float(phase_range[0]) < -1.0 or float(phase_range[1]) > 1.0:
            raise AssertionError(f"R={radius} phase field left [-1, 1]")
        if abs(float(metrics["total_phase_mass_error"])) > 1e-9:
            raise AssertionError(f"R={radius} did not conserve global phase mass")
        if float(metrics["maximum_speed"]) > 7e-5:
            raise AssertionError(f"R={radius} spurious-current gate failed")
        if float(metrics["late_pressure_jump_relative_spread"]) > 0.01:
            raise AssertionError(f"R={radius} pressure jump did not settle")
        cases.append(metrics)
        arrays.update(fields)

    inverse_radii = np.asarray([1.0 / float(item["radius"]) for item in cases])
    pressure_jumps = np.asarray(
        [float(item["pressure_jump_inside_minus_outside"]) for item in cases]
    )
    slope, intercept = np.polyfit(inverse_radii, pressure_jumps, deg=1)
    fitted = slope * inverse_radii + intercept
    total_variation = float(np.sum((pressure_jumps - np.mean(pressure_jumps)) ** 2))
    r_squared = float(
        1.0 - np.sum((pressure_jumps - fitted) ** 2) / total_variation
    )
    slope_through_origin = float(
        np.dot(inverse_radii, pressure_jumps)
        / np.dot(inverse_radii, inverse_radii)
    )
    slope_error = abs(slope_through_origin - sigma) / sigma
    if r_squared < 0.999 or slope_error > 0.04:
        raise AssertionError(
            "pressure jump did not follow the measured discrete Laplace trend "
            f"(R²={r_squared:.6g}, through-origin sigma error={slope_error:.3%})"
        )

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "five-radius periodic D2Q9 static-drop pressure sweep follows the discrete Laplace law",
        "execution": "classical NumPy two-distribution SRT LBM; no quantum circuit, simulator, or QPU",
        "grid": [GRID_SIZE, GRID_SIZE],
        "steps_per_drop": STEPS,
        "density_ratio": 1.0,
        "parameters": {
            "rho_liquid": params.rho_liquid,
            "rho_gas": params.rho_gas,
            "dynamic_viscosity_liquid": params.dynamic_viscosity_liquid,
            "dynamic_viscosity_gas": params.dynamic_viscosity_gas,
            "mobility": params.mobility,
            "phase_coupling": params.phase_coupling,
            "tau_phase": params.tau_phase,
            "bulk_energy": params.bulk_energy,
            "gradient_energy": params.gradient_energy,
            "interface_width_scale": interface_scale,
            "bulk_amplitude": AMPLITUDE,
        },
        "measured_discrete_planar_surface_tension": sigma,
        "pressure_jump_fit": {
            "regression": "pressure_jump = slope*(1/R) + intercept",
            "slope": float(slope),
            "intercept": float(intercept),
            "r_squared": r_squared,
            "through_origin_slope": slope_through_origin,
            "through_origin_slope_relative_error_to_discrete_sigma": slope_error,
        },
        "drop_cases": cases,
        "scope_limitations": [
            "radius sweep at one 64x64 lattice spacing; this is not spatial grid refinement",
            "equal phase densities only; no high-density-ratio interface stability claim",
            "the pressure initializer balances the resolvable periodic capillary-force component and reports its residual",
            "single-relaxation-time periodic LBM only; no wall wetting, dynamic interface, or dam-break validation",
            "no Qiskit execution, noisy simulator, or physical QPU result",
        ],
        "raw_arrays": "laplace_radius_sweep.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "laplace_radius_sweep.npz", **arrays)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# 64x64 D2Q9 Laplace-pressure radius sweep\n\n"
        "Five equal-density static drops (radii 10, 12, 14, 16, and 18) were "
        "initialized with the discrete capillary-pressure balance and evolved for "
        "200 periodic SRT-LBM steps. The report compares each measured pressure "
        "jump to the planar-stencil `sigma/R` estimate and fits pressure against "
        "inverse radius. The varying-radius study uses one lattice spacing; it is "
        "not spatial grid refinement or high-density-ratio validation. The raw "
        "fields and full metrics are in `laplace_radius_sweep.npz` and `validation.json`.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-lbm-laplace-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_lbm_laplace" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "measured_discrete_sigma": report[
                    "measured_discrete_planar_surface_tension"
                ],
                "pressure_jump_fit": report["pressure_jump_fit"],
                "relative_errors": [
                    item["relative_error_to_discrete_sigma_over_radius"]
                    for item in report["drop_cases"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
