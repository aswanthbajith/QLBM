"""Freely advect a high-density-ratio drop with the continuum NSCH solver.

This periodic, uniformly translating drop checks dynamic transport and global
budgets for the classical continuum backend. It is not a kinetic-LBM, wall,
dam-break, or quantum-hardware validation.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_solver as solver


ROOT = Path(__file__).resolve().parent
GRID = 64
DX = 1.0
RADIUS = 12.0
AMPLITUDE = 0.9999
BULK_ENERGY = 0.01
GRADIENT_ENERGY = 0.0325
MOBILITY = 1e-4
RHO_LIQUID = 1000.0
RHO_GAS = 1.2
VELOCITY = (0.1, 0.0)
DT = 0.05
STEPS = 100


def _periodic_distance(
    grid: int, center_x: float, center_y: float, dx: float
) -> np.ndarray:
    y, x = np.indices((grid, grid), dtype=np.float64)
    length = grid * dx
    x = ((x * dx - center_x + length / 2.0) % length) - length / 2.0
    y = ((y * dx - center_y + length / 2.0) % length) - length / 2.0
    return np.hypot(x, y)


def _periodic_center(phi: np.ndarray) -> tuple[float, float]:
    ny, nx = phi.shape
    liquid_volume_fraction = 0.5 * (1.0 + phi)
    x = np.arange(nx, dtype=np.float64)
    y = np.arange(ny, dtype=np.float64)
    moment_x = np.sum(
        liquid_volume_fraction * np.exp(2j * np.pi * x[None, :] / nx)
    )
    moment_y = np.sum(
        liquid_volume_fraction * np.exp(2j * np.pi * y[:, None] / ny)
    )
    if abs(moment_x) <= 1e-14 or abs(moment_y) <= 1e-14:
        raise ArithmeticError("phase field has no resolvable periodic drop center")
    return (
        float((np.angle(moment_x) * nx / (2.0 * np.pi)) % nx),
        float((np.angle(moment_y) * ny / (2.0 * np.pi)) % ny),
    )


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    interface_scale = np.sqrt(2.0 * GRADIENT_ENERGY / BULK_ENERGY)
    initial_center = (GRID * DX / 2.0, GRID * DX / 2.0)
    radius_field = _periodic_distance(GRID, *initial_center, DX)
    phi_initial = AMPLITUDE * np.tanh((RADIUS - radius_field) / interface_scale)
    velocity_initial = np.zeros(phi_initial.shape + (2,), dtype=np.float64)
    velocity_initial[..., 0] = VELOCITY[0]
    velocity_initial[..., 1] = VELOCITY[1]
    pressure_initial = np.zeros_like(phi_initial)
    params = solver.TwoPhaseParameters(
        rho_liquid=RHO_LIQUID,
        rho_gas=RHO_GAS,
        viscosity_liquid=0.1 * RHO_LIQUID,
        viscosity_gas=0.1 * RHO_GAS,
        mobility=MOBILITY,
        bulk_energy=BULK_ENERGY,
        gradient_energy=GRADIENT_ENERGY,
        dx=DX,
        dt=DT,
        pressure_tolerance=1e-10,
        pressure_max_iterations=2000,
    )
    state = solver.TwoPhaseState(phi_initial, velocity_initial, pressure_initial)
    initial_density = solver.mixture_density(phi_initial, params)
    initial_momentum = np.sum(
        initial_density[..., None] * velocity_initial, axis=(0, 1)
    ) * DX**2
    center_initial = _periodic_center(phi_initial)
    maximum_speed = 0.0
    maximum_divergence = 0.0
    maximum_pressure_residual = 0.0
    maximum_pressure_iterations = 0
    maximum_step_phase_mass_error = 0.0
    maximum_step_mixture_mass_error = 0.0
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
        maximum_step_phase_mass_error = max(
            maximum_step_phase_mass_error,
            abs(diagnostics.phase_mass_after - diagnostics.phase_mass_before),
        )
        maximum_step_mixture_mass_error = max(
            maximum_step_mixture_mass_error,
            abs(diagnostics.mixture_mass_after - diagnostics.mixture_mass_before),
        )

    final_density = solver.mixture_density(state.phi, params)
    final_momentum = np.sum(
        final_density[..., None] * state.velocity, axis=(0, 1)
    ) * DX**2
    center_final = _periodic_center(state.phi)
    displacement = (
        float((center_final[0] - center_initial[0] + GRID * DX / 2.0) % (GRID * DX) - GRID * DX / 2.0),
        float((center_final[1] - center_initial[1] + GRID * DX / 2.0) % (GRID * DX) - GRID * DX / 2.0),
    )
    expected_displacement = (
        VELOCITY[0] * DT * STEPS,
        VELOCITY[1] * DT * STEPS,
    )
    expected_center = (
        initial_center[0] + expected_displacement[0],
        initial_center[1] + expected_displacement[1],
    )
    expected_distance = _periodic_distance(GRID, *expected_center, DX)
    expected_phi = AMPLITUDE * np.tanh(
        (RADIUS - expected_distance) / interface_scale
    )
    translation_error = float(
        np.max(np.abs(np.asarray(displacement) - np.asarray(expected_displacement)))
    )
    profile_error = float(np.max(np.abs(state.phi - expected_phi)))
    phase_mass_error = float(np.sum(state.phi - phi_initial) * DX**2)
    mixture_mass_error = float(np.sum(final_density - initial_density) * DX**2)
    relative_momentum_error = float(
        np.max(np.abs(final_momentum - initial_momentum))
        / max(1.0, float(np.max(np.abs(initial_momentum))))
    )
    effective_density_ratio = float(
        np.max(initial_density) / np.min(initial_density)
    )
    gates = {
        "translation_error_below_1e-5_cells": translation_error < 1e-5,
        "profile_max_error_below_5e-4": profile_error < 5e-4,
        "relative_momentum_error_below_1e-10": relative_momentum_error < 1e-10,
        "phase_mass_error_below_1e-9": abs(phase_mass_error) < 1e-9,
        "mixture_mass_error_below_1e-8": abs(mixture_mass_error) < 1e-8,
        "maximum_divergence_below_1e-10": maximum_divergence < 1e-10,
        "maximum_speed_within_1e-5_of_target": bool(
            abs(maximum_speed - float(np.hypot(*VELOCITY))) < 1e-5
        ),
        "pressure_residual_below_1p1e-10": maximum_pressure_residual < 1.1e-10,
        "pressure_solver_never_hits_iteration_limit": maximum_pressure_iterations < params.pressure_max_iterations,
        "phase_field_remains_bounded": float(np.min(state.phi)) >= -1.0 and float(np.max(state.phi)) <= 1.0,
    }
    failed = [name for name, passed in gates.items() if not passed]
    if failed:
        raise AssertionError(f"high-density advection failed gates {failed}")

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "high-density freely translating drop validated for the periodic continuum NSCH backend",
        "execution": "classical NumPy spectral NSCH solver; no quantum circuit, simulator, or QPU",
        "model": "variable-density incompressible Navier--Stokes/Cahn--Hilliard with conservative Korteweg stress and pressure projection",
        "grid": [GRID, GRID],
        "dx": DX,
        "dt": DT,
        "steps": STEPS,
        "density_pair_liquid_gas": [RHO_LIQUID, RHO_GAS],
        "nominal_density_ratio": RHO_LIQUID / RHO_GAS,
        "effective_initial_density_ratio": effective_density_ratio,
        "drop_radius": RADIUS,
        "interface_scale": interface_scale,
        "mobility": MOBILITY,
        "initial_velocity": list(VELOCITY),
        "initial_center": list(center_initial),
        "final_center": list(center_final),
        "observed_displacement": list(displacement),
        "expected_displacement": list(expected_displacement),
        "translation_error": translation_error,
        "analytic_profile_max_error": profile_error,
        "phase_mass_total_error": phase_mass_error,
        "mixture_mass_total_error": mixture_mass_error,
        "relative_global_momentum_error": relative_momentum_error,
        "momentum_change": (final_momentum - initial_momentum).tolist(),
        "maximum_speed": maximum_speed,
        "maximum_divergence": maximum_divergence,
        "maximum_pressure_residual": maximum_pressure_residual,
        "maximum_pressure_iterations": maximum_pressure_iterations,
        "pressure_iteration_limit": params.pressure_max_iterations,
        "maximum_step_phase_mass_error": maximum_step_phase_mass_error,
        "maximum_step_mixture_mass_error": maximum_step_mixture_mass_error,
        "phase_range_after": [float(np.min(state.phi)), float(np.max(state.phi))],
        "gates": gates,
        "scope_limitations": [
            "one periodic translating circular drop with uniform initial velocity",
            "one density pair and one grid; no spatial convergence claim",
            "validates the continuum backend, not the separate D2Q9 population LBM",
            "does not validate capillary-driven high-density transients, walls, or dam-break behavior",
            "no Qiskit circuit, noisy simulation, or physical QPU result",
        ],
        "raw_arrays": "high_density_advection_fields.npz",
    }
    serialized_report = json.dumps(report, indent=2) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "high_density_advection_fields.npz",
        phi_initial=phi_initial,
        velocity_initial=velocity_initial,
        pressure_initial=pressure_initial,
        density_initial=initial_density,
        phi_final=state.phi,
        velocity_final=state.velocity,
        pressure_final=state.pressure,
        density_final=final_density,
        phi_analytic_translated=expected_phi,
    )
    (output / "validation.json").write_text(
        serialized_report, encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# High-density continuum advection validation\n\n"
        "`high_density_advection_fields.npz` preserves the initial and final phase, "
        "velocity, pressure, density, and analytically translated phase profile. "
        "`validation.json` records a 100-step periodic translation test at effective "
        "density ratio about 800, including translation/profile error, phase and "
        "mixture mass, physical momentum, divergence, and pressure-solve gates. This "
        "is a continuum NSCH result for one uniformly translating drop, not a kinetic "
        "LBM, capillary-driven transient, dam-break, or QPU validation.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-high-density-advection-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_solver_high_density_advection" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "effective_density_ratio": report["effective_initial_density_ratio"],
                "observed_displacement": report["observed_displacement"],
                "expected_displacement": report["expected_displacement"],
                "translation_error": report["translation_error"],
                "profile_max_error": report["analytic_profile_max_error"],
                "relative_momentum_error": report["relative_global_momentum_error"],
                "maximum_divergence": report["maximum_divergence"],
                "maximum_pressure_iterations": report["maximum_pressure_iterations"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
