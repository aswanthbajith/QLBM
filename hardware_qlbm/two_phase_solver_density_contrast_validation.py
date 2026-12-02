"""High-density static-drop validation for the continuum periodic NSCH solver.

This checks one static diffuse interface at three grid spacings. The result
targets the classical spectral solver and does not validate the separate D2Q9
population model or any quantum execution path.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

import two_phase_solver as solver


ROOT = Path(__file__).resolve().parent
DOMAIN_LENGTH = 64.0
RADIUS = 12.0
BULK_ENERGY = 0.01
GRADIENT_ENERGY = 0.0325
MOBILITY = 0.01
RHO_LIQUID = 1000.0
RHO_GAS = 1.2
DX_VALUES = (1.0, 0.5, 0.25)
PRESSURE_TOLERANCE = 1e-10
MAX_PRESSURE_ITERATIONS = 2000


@lru_cache(maxsize=1)
def _diffuse_pressure_reference() -> float:
    """Integrate the radial Korteweg stress for the declared tanh profile."""
    interface_scale = np.sqrt(2.0 * GRADIENT_ENERGY / BULK_ENERGY)
    offset = np.linspace(
        -4.5 * interface_scale,
        7.0 * interface_scale,
        250_001,
        dtype=np.float64,
    )
    radial_coordinate = RADIUS + offset
    profile_derivative = -1.0 / (
        interface_scale * np.cosh(offset / interface_scale) ** 2
    )
    return float(
        np.trapezoid(
            GRADIENT_ENERGY * profile_derivative**2 / radial_coordinate,
            offset,
        )
    )


def _run_case(dx: float) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    grid = round(DOMAIN_LENGTH / dx)
    y, x = np.indices((grid, grid), dtype=np.float64)
    x = (x - grid // 2) * dx
    y = (y - grid // 2) * dx
    radial_distance = np.hypot(x, y)
    interface_scale = np.sqrt(2.0 * GRADIENT_ENERGY / BULK_ENERGY)
    phi = np.tanh((RADIUS - radial_distance) / interface_scale)
    velocity = np.zeros(phi.shape + (2,), dtype=np.float64)
    pressure = np.zeros_like(phi)
    params = solver.TwoPhaseParameters(
        rho_liquid=RHO_LIQUID,
        rho_gas=RHO_GAS,
        viscosity_liquid=0.1 * RHO_LIQUID,
        viscosity_gas=0.1 * RHO_GAS,
        mobility=MOBILITY,
        bulk_energy=BULK_ENERGY,
        gradient_energy=GRADIENT_ENERGY,
        dx=dx,
        dt=1e-3 * dx**4,
        pressure_tolerance=PRESSURE_TOLERANCE,
        pressure_max_iterations=MAX_PRESSURE_ITERATIONS,
    )
    state = solver.TwoPhaseState(phi, velocity, pressure)

    # This is the right-hand side used by the projection; record its actual
    # residual scale so the report can verify the declared tolerance.
    phi_trial = phi + params.dt * solver.phase_rhs(phi, velocity, params)
    rho_trial = solver.mixture_density(phi_trial, params)
    velocity_star = (
        params.dt
        * solver.capillary_force(phi, params)
        / rho_trial[..., None]
    )
    projection_rhs = -solver.divergence(velocity_star, params.dx) / params.dt
    projection_rhs -= np.mean(projection_rhs)
    residual_target = params.pressure_tolerance * max(
        float(np.linalg.norm(projection_rhs)), 1.0
    )

    advanced, diagnostics = solver.step(state, params)
    inside = radial_distance < RADIUS - 3.0 * interface_scale
    outside = radial_distance > RADIUS + 3.0 * interface_scale
    if not np.any(inside) or not np.any(outside):
        raise AssertionError("static-drop pressure masks need bulk samples on both sides")
    pressure_jump = float(
        np.mean(advanced.pressure[inside]) - np.mean(advanced.pressure[outside])
    )
    speed = np.linalg.norm(advanced.velocity, axis=-1)
    relative_pressure_error = abs(pressure_jump - _diffuse_pressure_reference()) / abs(
        _diffuse_pressure_reference()
    )
    phase_mass_error = diagnostics.phase_mass_after - diagnostics.phase_mass_before
    mixture_mass_error = diagnostics.mixture_mass_after - diagnostics.mixture_mass_before
    metrics: dict[str, object] = {
        "grid": [grid, grid],
        "dx": dx,
        "dt": params.dt,
        "nominal_density_ratio": RHO_LIQUID / RHO_GAS,
        "effective_initial_density_ratio": float(
            np.max(solver.mixture_density(phi, params))
            / np.min(solver.mixture_density(phi, params))
        ),
        "drop_radius": RADIUS,
        "interface_scale": interface_scale,
        "pressure_jump": pressure_jump,
        "diffuse_korteweg_reference": _diffuse_pressure_reference(),
        "relative_pressure_error": relative_pressure_error,
        "maximum_speed": float(np.max(speed)),
        "maximum_divergence": diagnostics.max_divergence,
        "pressure_iterations": diagnostics.pressure_iterations,
        "pressure_iteration_limit": params.pressure_max_iterations,
        "pressure_residual": diagnostics.pressure_residual,
        "pressure_residual_target": residual_target,
        "phase_mass_error": phase_mass_error,
        "mixture_mass_error": mixture_mass_error,
        "phase_range_after": [diagnostics.min_phi, diagnostics.max_phi],
    }
    gates = {
        "pressure_matches_diffuse_reference": relative_pressure_error < 5e-5,
        "pressure_solver_met_declared_tolerance": diagnostics.pressure_residual <= 1.1 * residual_target,
        "pressure_solver_did_not_hit_iteration_limit": diagnostics.pressure_iterations < params.pressure_max_iterations,
        "maximum_speed_below_1e-8": metrics["maximum_speed"] < 1e-8,
        "maximum_divergence_below_1e-10": diagnostics.max_divergence < 1e-10,
        "phase_field_remains_bounded": diagnostics.min_phi >= -1.0 and diagnostics.max_phi <= 1.0,
        "phase_mass_error_below_1e-9": abs(phase_mass_error) < 1e-9,
        "mixture_mass_error_below_1e-8": abs(mixture_mass_error) < 1e-8,
    }
    failed = [name for name, passed in gates.items() if not passed]
    if failed:
        raise AssertionError(f"dx={dx} failed validation gates: {failed}; metrics={metrics}")
    metrics["gates"] = gates

    key = f"dx_{str(dx).replace('.', 'p')}"
    arrays = {
        f"phi_initial_{key}": phi,
        f"phi_after_{key}": advanced.phi,
        f"velocity_after_{key}": advanced.velocity,
        f"pressure_after_{key}": advanced.pressure,
        f"radial_distance_{key}": radial_distance,
    }
    return metrics, arrays


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    cases: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {}
    for dx in DX_VALUES:
        metrics, case_arrays = _run_case(dx)
        cases.append(metrics)
        arrays.update(case_arrays)

    pressure_values = [float(case["pressure_jump"]) for case in cases]
    pressure_spread = (max(pressure_values) - min(pressure_values)) / float(
        np.mean(pressure_values)
    )
    if pressure_spread >= 5e-5:
        raise AssertionError(
            f"high-density pressure refinement spread {pressure_spread:.3e} exceeds 5e-5"
        )

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "high-density static-drop pressure validated against an independent diffuse-stress integral at three resolutions",
        "execution": "classical NumPy spectral NSCH solver; no quantum circuit, simulator, or QPU",
        "model": "periodic incompressible Navier--Stokes/Cahn--Hilliard with variable density, projection, and conservative Korteweg stress",
        "density_pair_liquid_gas": [RHO_LIQUID, RHO_GAS],
        "nominal_density_ratio": RHO_LIQUID / RHO_GAS,
        "grid_spacings": list(DX_VALUES),
        "relative_pressure_refinement_spread": pressure_spread,
        "diffuse_korteweg_pressure_reference": _diffuse_pressure_reference(),
        "cases": cases,
        "scope_limitations": [
            "one static periodic circular drop and one material-density pair",
            "this validates the continuum NSCH backend, not the separate D2Q9 kinetic population backend",
            "does not establish dynamic high-density flow, wetting, dam-break agreement, or quantum execution",
        ],
        "raw_arrays": "density_contrast_interface_fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "density_contrast_interface_fields.npz", **arrays)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# High-density continuum interface validation\n\n"
        "`density_contrast_interface_fields.npz` preserves the initial and one-step "
        "phase, velocity, pressure, and radial-coordinate fields at dx=1, 0.5, and 0.25. "
        "`validation.json` compares the pressure jump for a static density-ratio "
        "1000:1.2 drop against an independent radial diffuse-Korteweg integral and "
        "records mass, speed, divergence, and pressure-solver residual gates. This "
        "validates one static case in the classical continuum backend only. It is not "
        "dynamic-flow, kinetic-LBM, dam-break, or QPU validation.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-density-contrast-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_solver_density_contrast" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "nominal_density_ratio": report["nominal_density_ratio"],
                "relative_pressure_refinement_spread": report[
                    "relative_pressure_refinement_spread"
                ],
                "cases": [
                    {
                        "grid": case["grid"],
                        "relative_pressure_error": case["relative_pressure_error"],
                        "pressure_iterations": case["pressure_iterations"],
                        "pressure_residual": case["pressure_residual"],
                        "maximum_speed": case["maximum_speed"],
                    }
                    for case in report["cases"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
