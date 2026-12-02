"""Resolved planar-interface and static-drop checks for the continuum NSCH solver.

This validation targets the classical spectral backend in ``two_phase_solver``.
It does not validate the separate D2Q9 kinetic implementation or any quantum
execution path.
"""
from __future__ import annotations

from datetime import datetime, timezone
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
INTERFACE_SCALE = np.sqrt(2.0 * GRADIENT_ENERGY / BULK_ENERGY)
SURFACE_TENSION = (2.0 * np.sqrt(2.0) / 3.0) * np.sqrt(
    BULK_ENERGY * GRADIENT_ENERGY
)


def _parameters(dx: float, dt: float) -> solver.TwoPhaseParameters:
    return solver.TwoPhaseParameters(
        rho_liquid=1.0,
        rho_gas=1.0,
        viscosity_liquid=0.1,
        viscosity_gas=0.1,
        mobility=MOBILITY,
        bulk_energy=BULK_ENERGY,
        gradient_energy=GRADIENT_ENERGY,
        dx=dx,
        dt=dt,
        pressure_tolerance=1e-10,
        pressure_max_iterations=3000,
    )


def _phase_crossings(field: np.ndarray, dx: float) -> list[float]:
    """Linearly interpolate zero crossings on a periodic row."""
    row = np.asarray(field, dtype=np.float64)
    crossings: list[float] = []
    for index, value in enumerate(row):
        next_index = (index + 1) % len(row)
        next_value = row[next_index]
        if value * next_value < 0.0:
            fraction = abs(value) / (abs(value) + abs(next_value))
            crossings.append((index + fraction) * dx)
    return crossings


def diffuse_drop_pressure_reference(radius: float) -> float:
    """Integrate the radial Korteweg stress for the declared tanh profile.

    For ``phi(r)=tanh((R-r)/xi)``, the radial capillary force is
    ``-kappa*(dphi/dr)^2/r``. Integrating its static pressure balance gives
    ``Delta p = kappa * integral((dphi/dr)^2/r dr)``. The integration window
    covers the resolved interface; the omitted tanh tails are below 1e-7 of
    the integral for the radii used in this validation.
    """
    if radius <= 4.5 * INTERFACE_SCALE:
        raise ValueError("drop radius must exceed 4.5 interface scales")
    offset = np.linspace(
        -4.5 * INTERFACE_SCALE,
        7.0 * INTERFACE_SCALE,
        250_001,
        dtype=np.float64,
    )
    radial_coordinate = radius + offset
    derivative = -1.0 / (
        INTERFACE_SCALE * np.cosh(offset / INTERFACE_SCALE) ** 2
    )
    integrand = (
        GRADIENT_ENERGY * derivative * derivative / radial_coordinate
    )
    return float(np.trapezoid(integrand, offset))


def _planar_interface() -> tuple[dict[str, object], dict[str, np.ndarray]]:
    dx = 1.0
    n = round(DOMAIN_LENGTH / dx)
    x = np.arange(n, dtype=np.float64) * dx
    amplitude = DOMAIN_LENGTH / (2.0 * np.pi * INTERFACE_SCALE)
    row = np.tanh(amplitude * np.cos(2.0 * np.pi * x / DOMAIN_LENGTH))
    phi = np.broadcast_to(row, (n, n)).copy()
    velocity = np.zeros((n, n, 2), dtype=np.float64)
    pressure = np.zeros((n, n), dtype=np.float64)
    params = _parameters(dx, dt=1e-3)
    state = solver.TwoPhaseState(phi, velocity, pressure)
    advanced, diagnostics = solver.step(state, params)

    initial_crossings = _phase_crossings(phi[n // 2], dx)
    final_crossings = _phase_crossings(advanced.phi[n // 2], dx)
    if len(initial_crossings) != 2 or len(final_crossings) != 2:
        raise AssertionError("periodic planar slab must retain two interface crossings")
    crossing_shift = max(
        abs(final - initial)
        for final, initial in zip(final_crossings, initial_crossings)
    )
    maximum_speed = float(np.max(np.linalg.norm(advanced.velocity, axis=-1)))
    phase_mass_error = diagnostics.phase_mass_after - diagnostics.phase_mass_before
    if maximum_speed > 1e-12:
        raise AssertionError(f"planar interface generated spurious speed {maximum_speed:.3e}")
    if crossing_shift > 1e-10:
        raise AssertionError(f"planar interface moved by {crossing_shift:.3e} lattice units")
    if abs(phase_mass_error) > 1e-10:
        raise AssertionError("planar-interface step failed phase-mass conservation")

    metrics: dict[str, object] = {
        "grid": [n, n],
        "dx": dx,
        "dt": params.dt,
        "interface_scale": INTERFACE_SCALE,
        "initial_crossings": initial_crossings,
        "final_crossings": final_crossings,
        "maximum_crossing_shift": crossing_shift,
        "maximum_speed": maximum_speed,
        "maximum_divergence": diagnostics.max_divergence,
        "phase_mass_error": phase_mass_error,
        "maximum_phase_change": float(np.max(np.abs(advanced.phi - phi))),
        "phase_range_after": [diagnostics.min_phi, diagnostics.max_phi],
    }
    arrays = {
        "planar_phi_initial": phi,
        "planar_phi_after": advanced.phi,
        "planar_velocity_after": advanced.velocity,
        "planar_pressure_after": advanced.pressure,
    }
    return metrics, arrays


def _static_drop(dx: float) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    n = round(DOMAIN_LENGTH / dx)
    y, x = np.indices((n, n), dtype=np.float64)
    x = (x - n // 2) * dx
    y = (y - n // 2) * dx
    radius_field = np.sqrt(x * x + y * y)
    phi = np.tanh((RADIUS - radius_field) / INTERFACE_SCALE)
    velocity = np.zeros((n, n, 2), dtype=np.float64)
    pressure = np.zeros((n, n), dtype=np.float64)
    # The explicit Cahn--Hilliard term has a fourth-order spatial stiffness;
    # scale dt with dx^4 while measuring the capillary pressure balance.
    params = _parameters(dx, dt=1e-3 * dx**4)
    state = solver.TwoPhaseState(phi, velocity, pressure)
    advanced, diagnostics = solver.step(state, params)

    inside = radius_field < RADIUS - 3.0 * INTERFACE_SCALE
    outside = radius_field > RADIUS + 3.0 * INTERFACE_SCALE
    if not np.any(inside) or not np.any(outside):
        raise AssertionError("static-drop pressure masks need bulk samples on both sides")
    pressure_jump = float(
        np.mean(advanced.pressure[inside]) - np.mean(advanced.pressure[outside])
    )
    diffuse_reference = diffuse_drop_pressure_reference(RADIUS)
    sharp_laplace = SURFACE_TENSION / RADIUS
    relative_diffuse_error = abs(pressure_jump - diffuse_reference) / diffuse_reference
    maximum_speed = float(np.max(np.linalg.norm(advanced.velocity, axis=-1)))
    phase_mass_error = diagnostics.phase_mass_after - diagnostics.phase_mass_before
    if relative_diffuse_error > 5e-5:
        raise AssertionError(
            "static-drop pressure does not match the diffuse Korteweg reference: "
            f"relative error {relative_diffuse_error:.3e}"
        )
    if maximum_speed > 1e-8:
        raise AssertionError(f"static drop has residual speed {maximum_speed:.3e}")
    if diagnostics.max_divergence > 1e-10:
        raise AssertionError("static-drop pressure projection is not divergence free")
    if abs(phase_mass_error) > 1e-9:
        raise AssertionError("static-drop step failed phase-mass conservation")

    key = f"dx_{str(dx).replace('.', 'p')}"
    metrics: dict[str, object] = {
        "grid": [n, n],
        "dx": dx,
        "dt": params.dt,
        "radius": RADIUS,
        "interface_scale": INTERFACE_SCALE,
        "pressure_jump": pressure_jump,
        "diffuse_korteweg_reference": diffuse_reference,
        "relative_error_to_diffuse_reference": relative_diffuse_error,
        "surface_tension_from_planar_profile": SURFACE_TENSION,
        "sharp_interface_laplace_prediction": sharp_laplace,
        "relative_difference_to_sharp_laplace": pressure_jump / sharp_laplace - 1.0,
        "maximum_speed": maximum_speed,
        "maximum_divergence": diagnostics.max_divergence,
        "pressure_residual": diagnostics.pressure_residual,
        "pressure_iterations": diagnostics.pressure_iterations,
        "phase_mass_error": phase_mass_error,
        "phase_range_after": [diagnostics.min_phi, diagnostics.max_phi],
    }
    arrays = {
        f"drop_phi_initial_{key}": phi,
        f"drop_phi_after_{key}": advanced.phi,
        f"drop_velocity_after_{key}": advanced.velocity,
        f"drop_pressure_after_{key}": advanced.pressure,
        f"drop_radius_field_{key}": radius_field,
    }
    return metrics, arrays


def run(output: Path) -> dict[str, object]:
    """Run the reproducible planar and three-level static-drop validation."""
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    planar, arrays = _planar_interface()
    refinements: list[dict[str, object]] = []
    for dx in (1.0, 0.5, 0.25):
        metrics, drop_arrays = _static_drop(dx)
        refinements.append(metrics)
        arrays.update(drop_arrays)

    pressure_values = [float(item["pressure_jump"]) for item in refinements]
    mean_pressure = float(np.mean(pressure_values))
    relative_spread = (max(pressure_values) - min(pressure_values)) / mean_pressure
    if relative_spread > 2e-5:
        raise AssertionError(
            f"static-drop pressure failed spatial convergence: spread {relative_spread:.3e}"
        )

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "continuum periodic planar interface and static-drop pressure validated under spatial refinement",
        "execution": "classical NumPy spectral NSCH solver; no quantum circuit, simulator, or QPU",
        "model": "incompressible periodic Navier--Stokes/Cahn--Hilliard with variable phase field and Korteweg stress",
        "free_energy": {
            "bulk_energy": BULK_ENERGY,
            "gradient_energy": GRADIENT_ENERGY,
            "mobility": MOBILITY,
            "interface_scale": INTERFACE_SCALE,
            "surface_tension": SURFACE_TENSION,
            "surface_tension_formula": "(2*sqrt(2)/3)*sqrt(bulk_energy*gradient_energy)",
        },
        "planar_interface": planar,
        "static_drop_spatial_refinement": refinements,
        "pressure_refinement_relative_spread": relative_spread,
        "scope_limitations": [
            "validates the continuum spectral backend, not the separate D2Q9 kinetic population backend",
            "static periodic interface only; no dynamic coalescence, wall wetting, or dam-break comparison",
            "one declared density ratio of 1:1 for the curved-drop balance",
            "no Qiskit circuit, measurement-driven feedback, noisy simulator, or physical QPU result",
        ],
        "raw_arrays": "interface_fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "interface_fields.npz", **arrays)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# Continuum two-phase interface validation\n\n"
        "`interface_fields.npz` preserves the planar-interface and static-drop fields. "
        "`validation.json` reports a one-step stationary planar slab, a static circular "
        "drop at three spatial resolutions over a fixed physical domain, the analytical "
        "surface tension, the sharp-interface Laplace estimate, and an independent "
        "radial diffuse-Korteweg pressure integral for the initialized tanh profile. "
        "This validates only the classical spectral NSCH backend. It does not validate "
        "the separate population LBM, dynamic wetting, dam-break flow, or quantum/QPU execution.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("two-phase-interface-%Y%m%dT%H%M%SZ")
    output = ROOT / "increment_results" / "two_phase_interface" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "planar_interface": report["planar_interface"],
                "static_drop_spatial_refinement": report["static_drop_spatial_refinement"],
                "pressure_refinement_relative_spread": report[
                    "pressure_refinement_relative_spread"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
