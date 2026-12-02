"""High-density capillary shape-response check for the continuum NSCH solver.

Mobility is zero in both cases so phase diffusion cannot cause shape change.
An ellipse is compared with an equal-area circular control. This is a
qualitative continuum-model check, not an independent transient oracle.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_solver as solver


ROOT = Path(__file__).resolve().parent
GRID = 64
RADIUS_X = 14.0
RADIUS_Y = 10.5
RADIUS_CIRCLE = float(np.sqrt(RADIUS_X * RADIUS_Y))
AMPLITUDE = 0.9999
BULK_ENERGY = 0.01
GRADIENT_ENERGY = 0.0325
RHO_LIQUID = 10.0
RHO_GAS = 0.012
KINEMATIC_VISCOSITY = 0.01
MOBILITY = 0.0
DT = 0.2
STEPS = 100


def _aspect_ratio(phi: np.ndarray) -> float:
    ny, nx = phi.shape
    alpha = 0.5 * (1.0 + phi)
    x = np.arange(nx, dtype=np.float64)
    y = np.arange(ny, dtype=np.float64)
    moment_x = np.sum(alpha * np.exp(2j * np.pi * x[None, :] / nx))
    moment_y = np.sum(alpha * np.exp(2j * np.pi * y[:, None] / ny))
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


def _initial_phase(shape: str) -> np.ndarray:
    y, x = np.indices((GRID, GRID), dtype=np.float64)
    x -= GRID // 2
    y -= GRID // 2
    interface_scale = np.sqrt(2.0 * GRADIENT_ENERGY / BULK_ENERGY)
    if shape == "ellipse":
        normalized_radius = np.sqrt((x / RADIUS_X) ** 2 + (y / RADIUS_Y) ** 2)
        physical_radius = normalized_radius * RADIUS_CIRCLE
    elif shape == "circle":
        physical_radius = np.hypot(x, y)
    else:
        raise ValueError(f"unknown control shape: {shape}")
    return AMPLITUDE * np.tanh((RADIUS_CIRCLE - physical_radius) / interface_scale)


def _parameters() -> solver.TwoPhaseParameters:
    return solver.TwoPhaseParameters(
        rho_liquid=RHO_LIQUID,
        rho_gas=RHO_GAS,
        viscosity_liquid=KINEMATIC_VISCOSITY * RHO_LIQUID,
        viscosity_gas=KINEMATIC_VISCOSITY * RHO_GAS,
        mobility=MOBILITY,
        bulk_energy=BULK_ENERGY,
        gradient_energy=GRADIENT_ENERGY,
        dx=1.0,
        dt=DT,
        pressure_tolerance=1e-10,
        pressure_max_iterations=2000,
    )


def _run_case(shape: str) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    phi_initial = _initial_phase(shape)
    state = solver.TwoPhaseState(
        phi=phi_initial,
        velocity=np.zeros(phi_initial.shape + (2,), dtype=np.float64),
        pressure=np.zeros_like(phi_initial),
    )
    params = _parameters()
    density_initial = solver.mixture_density(phi_initial, params)
    momentum_initial = np.sum(
        density_initial[..., None] * state.velocity, axis=(0, 1)
    )
    energy_initial = solver.free_energy(phi_initial, params)
    aspect_initial = _aspect_ratio(phi_initial)
    maximum_speed = 0.0
    maximum_divergence = 0.0
    maximum_pressure_residual = 0.0
    maximum_pressure_iterations = 0
    maximum_phase_mass_step_error = 0.0
    maximum_mixture_mass_step_error = 0.0
    for _ in range(STEPS):
        state, diagnostics = solver.step(state, params)
        maximum_speed = max(
            maximum_speed,
            float(np.max(np.linalg.norm(state.velocity, axis=-1))),
        )
        maximum_divergence = max(maximum_divergence, diagnostics.max_divergence)
        maximum_pressure_residual = max(
            maximum_pressure_residual, diagnostics.pressure_residual
        )
        maximum_pressure_iterations = max(
            maximum_pressure_iterations, diagnostics.pressure_iterations
        )
        maximum_phase_mass_step_error = max(
            maximum_phase_mass_step_error,
            abs(diagnostics.phase_mass_after - diagnostics.phase_mass_before),
        )
        maximum_mixture_mass_step_error = max(
            maximum_mixture_mass_step_error,
            abs(diagnostics.mixture_mass_after - diagnostics.mixture_mass_before),
        )
    density_final = solver.mixture_density(state.phi, params)
    momentum_final = np.sum(
        density_final[..., None] * state.velocity, axis=(0, 1)
    )
    energy_final = solver.free_energy(state.phi, params)
    aspect_final = _aspect_ratio(state.phi)
    phase_mass_error = float(np.sum(state.phi - phi_initial))
    mixture_mass_error = float(np.sum(density_final - density_initial))
    momentum_change_max_abs = float(
        np.max(np.abs(momentum_final - momentum_initial))
    )
    metrics: dict[str, object] = {
        "shape": shape,
        "aspect_ratio_initial": aspect_initial,
        "aspect_ratio_final": aspect_final,
        "aspect_ratio_change": aspect_final - aspect_initial,
        "free_energy_initial": energy_initial,
        "free_energy_final": energy_final,
        "free_energy_change": energy_final - energy_initial,
        "phase_mass_total_error": phase_mass_error,
        "mixture_mass_total_error": mixture_mass_error,
        "global_momentum_change_max_abs": momentum_change_max_abs,
        "maximum_speed": maximum_speed,
        "maximum_divergence": maximum_divergence,
        "maximum_pressure_residual": maximum_pressure_residual,
        "maximum_pressure_iterations": maximum_pressure_iterations,
        "maximum_phase_mass_step_error": maximum_phase_mass_step_error,
        "maximum_mixture_mass_step_error": maximum_mixture_mass_step_error,
        "phase_range_final": [float(np.min(state.phi)), float(np.max(state.phi))],
    }
    arrays = {
        f"phi_initial_{shape}": phi_initial,
        f"phi_final_{shape}": state.phi,
        f"velocity_final_{shape}": state.velocity,
        f"pressure_final_{shape}": state.pressure,
        f"density_final_{shape}": density_final,
    }
    return metrics, arrays


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    ellipse, ellipse_arrays = _run_case("ellipse")
    circle, circle_arrays = _run_case("circle")
    params = _parameters()
    initial_density = solver.mixture_density(_initial_phase("ellipse"), params)
    effective_density_ratio = float(
        np.max(initial_density) / np.min(initial_density)
    )
    gates = {
        "ellipse_aspect_ratio_decreased_by_more_than_2e-4": float(
            ellipse["aspect_ratio_change"]
        ) < -2e-4,
        "ellipse_free_energy_decreased": float(ellipse["free_energy_change"]) < 0.0,
        "circle_remained_round_within_1e-8": abs(
            float(circle["aspect_ratio_change"])
        ) < 1e-8,
        "ellipse_momentum_error_below_1e-12": float(
            ellipse["global_momentum_change_max_abs"]
        ) < 1e-12,
        "ellipse_phase_mass_error_below_1e-9": abs(
            float(ellipse["phase_mass_total_error"])
        ) < 1e-9,
        "ellipse_mixture_mass_error_below_1e-8": abs(
            float(ellipse["mixture_mass_total_error"])
        ) < 1e-8,
        "ellipse_divergence_below_1e-10": float(
            ellipse["maximum_divergence"]
        ) < 1e-10,
        "ellipse_pressure_residual_below_1p1e-10": float(
            ellipse["maximum_pressure_residual"]
        ) < 1.1e-10,
        "both_phase_fields_remained_bounded": all(
            min(item["phase_range_final"]) >= -1.0
            and max(item["phase_range_final"]) <= 1.0
            for item in (ellipse, circle)
        ),
    }
    failed = [name for name, passed in gates.items() if not passed]
    if failed:
        raise AssertionError(f"high-density capillary-response gates failed: {failed}")

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "qualitative high-density capillary shape response validated in the continuum NSCH model",
        "execution": "classical NumPy spectral NSCH solver; no quantum circuit, simulator, or QPU",
        "model": "periodic variable-density incompressible Navier--Stokes/Cahn--Hilliard with conservative Korteweg stress and pressure projection",
        "grid": [GRID, GRID],
        "dx": 1.0,
        "dt": DT,
        "steps": STEPS,
        "total_time": DT * STEPS,
        "density_pair_liquid_gas": [RHO_LIQUID, RHO_GAS],
        "nominal_density_ratio": RHO_LIQUID / RHO_GAS,
        "effective_initial_density_ratio": effective_density_ratio,
        "kinematic_viscosity_liquid_gas": [KINEMATIC_VISCOSITY] * 2,
        "mobility": MOBILITY,
        "free_energy_parameters": {
            "bulk_energy": BULK_ENERGY,
            "gradient_energy": GRADIENT_ENERGY,
        },
        "ellipse": ellipse,
        "equal_area_circle_control": circle,
        "gates": gates,
        "scope_limitations": [
            "density and viscosity were scaled together to set the inertial/capillary time scale while preserving the nominal density ratio and kinematic viscosity",
            "one grid, one ellipse, and one circular control; no spatial convergence claim",
            "mobility is zero, so the shape response comes through hydrodynamic stress and advection rather than Cahn--Hilliard diffusion",
            "qualitative response only; no independent time-resolved capillary transient reference",
            "does not validate the separate D2Q9 population LBM, physical water-air parameters, wetting, or dam-break behavior",
        ],
        "raw_arrays": "capillary_relaxation_fields.npz",
    }
    serialized_report = json.dumps(report, indent=2) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "capillary_relaxation_fields.npz",
        **ellipse_arrays,
        **circle_arrays,
    )
    (output / "validation.json").write_text(
        serialized_report, encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# High-density continuum capillary relaxation\n\n"
        "`capillary_relaxation_fields.npz` preserves the initial and final phase "
        "fields and final velocity, pressure, and density for a mobility-zero "
        "elliptical drop and an equal-area circular control. `validation.json` "
        "records 100 periodic NSCH steps at nominal density ratio 833:1, with "
        "density/viscosity scaled together to make the tested time horizon useful. "
        "The ellipse becomes slightly rounder and loses free energy while the circle "
        "stays round. This is a qualitative continuum-model response without an "
        "independent transient oracle; it is not physical water-air validation, a "
        "kinetic-LBM result, or QPU evidence.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-capillary-relaxation-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_solver_capillary_relaxation" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "effective_density_ratio": report["effective_initial_density_ratio"],
                "ellipse_aspect_ratio_change": report["ellipse"]["aspect_ratio_change"],
                "ellipse_free_energy_change": report["ellipse"]["free_energy_change"],
                "circle_aspect_ratio_change": report[
                    "equal_area_circle_control"
                ]["aspect_ratio_change"],
                "maximum_ellipse_speed": report["ellipse"]["maximum_speed"],
                "gates": report["gates"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
