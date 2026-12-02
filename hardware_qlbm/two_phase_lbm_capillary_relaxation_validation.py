"""Capillary-driven relaxation of an elliptical D2Q9 phase-field drop.

This scoped equal-density check releases a weakly elliptical drop from rest and
tracks whether the coupled kinetic model moves it toward a circle. A pressure-
balanced circular drop is included as the static-current control. Two phase
mobilities are compared at fixed phase relaxation time to distinguish the
observed flow-driven shape change from phase diffusion alone.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm


ROOT = Path(__file__).resolve().parent
GRID_SIZE = 64
DROP_RADIUS = 12.0
ELLIPTICITY = 0.04
AMPLITUDE = 0.99
BULK_ENERGY = 0.01
GRADIENT_ENERGY = 0.0325
STEPS = 100
MOBILITIES = (1e-6, 1e-4)


def _parameters(mobility: float) -> lbm.LBMParameters:
    return lbm.LBMParameters(
        rho_liquid=1.0,
        rho_gas=1.0,
        dynamic_viscosity_liquid=0.01,
        dynamic_viscosity_gas=0.01,
        mobility=mobility,
        phase_coupling=10.0 * mobility,
        bulk_energy=BULK_ENERGY,
        gradient_energy=GRADIENT_ENERGY,
        max_mach=0.2,
    )


def _ellipse_profile() -> np.ndarray:
    y, x = np.indices((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    dx = (x - GRID_SIZE / 2.0 + GRID_SIZE / 2.0) % GRID_SIZE - GRID_SIZE / 2.0
    dy = (y - GRID_SIZE / 2.0 + GRID_SIZE / 2.0) % GRID_SIZE - GRID_SIZE / 2.0
    radial = np.sqrt(
        (dx / (1.0 + ELLIPTICITY)) ** 2
        + (dy / (1.0 - ELLIPTICITY)) ** 2
    )
    width = np.sqrt(2.0 * GRADIENT_ENERGY / BULK_ENERGY)
    return AMPLITUDE * np.tanh((DROP_RADIUS - radial) / width)


def _circle_profile() -> np.ndarray:
    y, x = np.indices((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    dx = (x - GRID_SIZE / 2.0 + GRID_SIZE / 2.0) % GRID_SIZE - GRID_SIZE / 2.0
    dy = (y - GRID_SIZE / 2.0 + GRID_SIZE / 2.0) % GRID_SIZE - GRID_SIZE / 2.0
    radius = np.sqrt(dx * dx + dy * dy)
    width = np.sqrt(2.0 * GRADIENT_ENERGY / BULK_ENERGY)
    return AMPLITUDE * np.tanh((DROP_RADIUS - radius) / width)


def _aspect_ratio(phi: np.ndarray) -> float:
    """Principal-axis ratio of the liquid excess above the gas baseline."""
    weights = (np.asarray(phi, dtype=np.float64) + AMPLITUDE) / (2.0 * AMPLITUDE)
    y, x = np.indices(phi.shape, dtype=np.float64)
    x -= phi.shape[1] / 2.0
    y -= phi.shape[0] / 2.0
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
    bulk = params.bulk_energy * 0.25 * (phi * phi - 1.0) ** 2
    gradient_energy = 0.5 * params.gradient_energy * np.sum(grad_phi * grad_phi, axis=-1)
    return float(np.sum(bulk + gradient_energy))


def _run_ellipse(mobility: float) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    params = _parameters(mobility)
    phi_initial = _ellipse_profile()
    zero_velocity = np.zeros(phi_initial.shape + (2,), dtype=np.float64)
    # Zero pressure deliberately leaves the non-circular capillary stress unbalanced.
    state = lbm.initialize(phi_initial, zero_velocity, pressure=0.0, params=params)
    phi0, pressure0, velocity0, _, force0 = lbm.macros(state, params)
    density0 = params.density(phi0)
    mass0 = float(np.sum(phi0))
    momentum0 = np.sum(density0[..., None] * velocity0, axis=(0, 1))
    aspect0 = _aspect_ratio(phi0)
    free_energy0 = _free_energy(phi0, params)
    max_speed = 0.0
    max_mach = 0.0
    max_phase_mass_step_error = 0.0
    history: list[dict[str, float]] = []
    for step_index in range(1, STEPS + 1):
        state, diagnostics = lbm.step(state, params)
        max_speed = max(max_speed, diagnostics.max_speed)
        max_mach = max(max_mach, diagnostics.max_mach)
        max_phase_mass_step_error = max(
            max_phase_mass_step_error,
            abs(diagnostics.order_parameter_after - diagnostics.order_parameter_before),
        )
        if step_index in (25, 50, 75, STEPS):
            phi_checkpoint, _, velocity_checkpoint, _, _ = lbm.macros(state, params)
            history.append(
                {
                    "step": float(step_index),
                    "aspect_ratio": _aspect_ratio(phi_checkpoint),
                    "max_speed": float(np.max(np.linalg.norm(velocity_checkpoint, axis=-1))),
                    "min_phi": float(np.min(phi_checkpoint)),
                    "max_phi": float(np.max(phi_checkpoint)),
                }
            )

    phi_final, pressure_final, velocity_final, _, force_final = lbm.macros(state, params)
    density_final = params.density(phi_final)
    momentum_final = np.sum(density_final[..., None] * velocity_final, axis=(0, 1))
    mass_error = float(np.sum(phi_final) - mass0)
    momentum_change = momentum_final - momentum0
    relative_momentum_error = float(np.max(np.abs(momentum_change))) / max(
        1.0, float(np.max(np.abs(momentum0)))
    )
    aspect_final = _aspect_ratio(phi_final)
    free_energy_final = _free_energy(phi_final, params)
    gates = {
        "phase_field_bounded": bool(np.min(phi_final) >= -1.0 and np.max(phi_final) <= 1.0),
        "phase_mass_error_below_1e-8": bool(abs(mass_error) <= 1e-8),
        "low_mach_below_0p05": bool(max_mach <= 0.05),
        "aspect_ratio_decreased_by_more_than_1e-4": bool(aspect_final < aspect0 - 1e-4),
    }
    metrics: dict[str, object] = {
        "mobility": mobility,
        "phase_coupling": params.phase_coupling,
        "phase_relaxation_time": params.tau_phase,
        "flow_relaxation_time": float(params.tau_flow(np.asarray([1.0]))[0]),
        "steps": STEPS,
        "initial_aspect_ratio": aspect0,
        "final_aspect_ratio": aspect_final,
        "aspect_ratio_change": aspect_final - aspect0,
        "initial_free_energy": free_energy0,
        "final_free_energy": free_energy_final,
        "free_energy_change": free_energy_final - free_energy0,
        "initial_momentum": momentum0.tolist(),
        "final_momentum": momentum_final.tolist(),
        "momentum_change": momentum_change.tolist(),
        "relative_global_momentum_error": relative_momentum_error,
        "phase_mass_error": mass_error,
        "maximum_step_phase_mass_error": max_phase_mass_step_error,
        "maximum_speed": max_speed,
        "maximum_mach": max_mach,
        "final_phase_range": [float(np.min(phi_final)), float(np.max(phi_final))],
        "pressure_balance_initially_applied": False,
        "capillary_force_initial_max_abs": float(np.max(np.abs(force0))),
        "history": history,
        "gates": gates,
    }
    fields = {
        f"phi_initial_mobility_{mobility:g}": phi_initial,
        f"phi_final_mobility_{mobility:g}": phi_final,
        f"pressure_initial_mobility_{mobility:g}": pressure0,
        f"pressure_final_mobility_{mobility:g}": pressure_final,
        f"velocity_initial_mobility_{mobility:g}": velocity0,
        f"velocity_final_mobility_{mobility:g}": velocity_final,
        f"force_final_mobility_{mobility:g}": force_final,
    }
    return metrics, fields


def _run_circle_control() -> tuple[dict[str, object], dict[str, np.ndarray]]:
    params = _parameters(MOBILITIES[0])
    phi_initial = _circle_profile()
    pressure, pressure_balance = lbm.capillary_pressure_balance(phi_initial, params)
    velocity = np.zeros(phi_initial.shape + (2,), dtype=np.float64)
    state = lbm.initialize(phi_initial, velocity, pressure, params)
    phi0, pressure0, velocity0, _, _ = lbm.macros(state, params)
    initial_mass = float(np.sum(phi0))
    max_speed = 0.0
    max_mach = 0.0
    for _ in range(STEPS):
        state, diagnostics = lbm.step(state, params)
        max_speed = max(max_speed, diagnostics.max_speed)
        max_mach = max(max_mach, diagnostics.max_mach)
    phi_final, pressure_final, velocity_final, _, force_final = lbm.macros(state, params)
    final_aspect = _aspect_ratio(phi_final)
    mass_error = float(np.sum(phi_final) - initial_mass)
    gates = {
        "phase_field_bounded": bool(np.min(phi_final) >= -1.0 and np.max(phi_final) <= 1.0),
        "phase_mass_error_below_1e-8": bool(abs(mass_error) <= 1e-8),
        "circular_aspect_error_below_0p005": bool(abs(final_aspect - 1.0) <= 0.005),
        "spurious_speed_below_2e-4": bool(max_speed <= 2e-4),
        "low_mach_below_0p05": bool(max_mach <= 0.05),
    }
    metrics = {
        "steps": STEPS,
        "initial_aspect_ratio": _aspect_ratio(phi0),
        "final_aspect_ratio": final_aspect,
        "phase_mass_error": mass_error,
        "maximum_speed": max_speed,
        "maximum_mach": max_mach,
        "final_phase_range": [float(np.min(phi_final)), float(np.max(phi_final))],
        "pressure_balance": pressure_balance.__dict__,
        "scope": "pressure-balanced circular static-current control",
        "gates": gates,
    }
    fields = {
        "circle_phi_initial": phi_initial,
        "circle_phi_final": phi_final,
        "circle_pressure_initial": pressure0,
        "circle_pressure_final": pressure_final,
        "circle_velocity_initial": velocity0,
        "circle_velocity_final": velocity_final,
        "circle_force_final": force_final,
    }
    return metrics, fields


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    cases: list[dict[str, object]] = []
    fields: dict[str, np.ndarray] = {}
    for mobility in MOBILITIES:
        metrics, arrays = _run_ellipse(mobility)
        cases.append(metrics)
        fields.update(arrays)
    circle, circle_fields = _run_circle_control()
    fields.update(circle_fields)
    gates_passed = all(
        bool(gate)
        for case in cases
        for gate in case["gates"].values()  # type: ignore[union-attr]
    ) and all(bool(gate) for gate in circle["gates"].values())  # type: ignore[union-attr]
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "elliptical drop relaxes toward a circle while bounded and low-Mach" if gates_passed else "one or more capillary-relaxation gates failed",
        "execution": "classical NumPy two-distribution SRT LBM; no quantum circuit, simulator, or QPU",
        "grid": [GRID_SIZE, GRID_SIZE],
        "drop_radius": DROP_RADIUS,
        "ellipticity_parameter": ELLIPTICITY,
        "phase_amplitude": AMPLITUDE,
        "free_energy_parameters": {"bulk_energy": BULK_ENERGY, "gradient_energy": GRADIENT_ENERGY},
        "nominal_density_ratio": 1.0,
        "steps": STEPS,
        "circle_control": circle,
        "ellipse_cases": cases,
        "interpretation": "Nonzero velocity and decreasing aspect ratio show capillary-driven hydrodynamic response for this equal-density case. The mobility sweep is a sensitivity check, not an independent physical reference.",
        "limitations": [
            "one grid and one drop shape; no spatial convergence study",
            "equal phase densities only; high-density dynamic shape relaxation remains unvalidated",
            "aspect ratio is a second-moment diagnostic rather than an analytic transient solution",
            "no Qiskit execution, noisy simulator, or physical QPU result",
        ],
        "raw_arrays": "capillary_relaxation_fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "capillary_relaxation_fields.npz", **fields)
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Equal-density capillary-driven D2Q9 drop relaxation\n\n"
        "A weakly elliptical drop is released from rest without capillary-pressure "
        "balancing and evolved for 100 periodic D2Q9 steps. Two mobility values "
        "are compared at fixed phase relaxation time; a pressure-balanced circular "
        "drop is the static-current control. The report retains phase bounds/mass, "
        "aspect ratio, kinetic momentum, free energy, speed, and Mach number. This "
        "is an equal-density, single-grid capillary-flow check, not high-density "
        "dynamic validation, formal convergence, or QPU evidence. Raw fields are in "
        "`capillary_relaxation_fields.npz`.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("two-phase-lbm-capillary-relaxation-%Y%m%dT%H%M%SZ")
    output = args.output or ROOT / "increment_results" / "two_phase_lbm_capillary_relaxation" / stamp
    report = run(output)
    print(json.dumps({"output": str(output), **report}, indent=2))


if __name__ == "__main__":
    main()
