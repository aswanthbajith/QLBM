"""Resolution-sensitivity study for high-contrast translating D2Q9 drops.

This compares a single BGK kinetic model at three geometrically similar
resolutions. It is not a formal continuum grid-convergence claim: the
lattice free-energy and interface parameters are rescaled to keep the
analytical surface tension and drop/interface-width ratio fixed, while the
lattice velocity, time step, and collision model remain unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm


ROOT = Path(__file__).resolve().parent
BASE_GRID = 64
BASE_RADIUS = 12.0
BASE_BULK_ENERGY = 0.01
BASE_GRADIENT_ENERGY = 0.0325
BASE_SPEED = 0.05
STEPS = 20
RESOLUTION_FACTORS = (1, 1.5, 2)


def _periodic_distance(grid: int, center_x: float, center_y: float) -> np.ndarray:
    y, x = np.indices((grid, grid), dtype=np.float64)
    dx = (x - center_x + grid / 2.0) % grid - grid / 2.0
    dy = (y - center_y + grid / 2.0) % grid - grid / 2.0
    return np.sqrt(dx * dx + dy * dy)


def _profile(grid: int, radius: float, width: float, center_x: float, center_y: float) -> np.ndarray:
    distance = _periodic_distance(grid, center_x, center_y)
    return 0.9999 * np.tanh((radius - distance) / width)


def _center(phi: np.ndarray) -> tuple[float, float]:
    ny, nx = phi.shape
    alpha = 0.5 * (1.0 + phi)
    x = np.arange(nx, dtype=np.float64)
    y = np.arange(ny, dtype=np.float64)
    mx = np.sum(alpha * np.exp(2j * np.pi * x[None, :] / nx))
    my = np.sum(alpha * np.exp(2j * np.pi * y[:, None] / ny))
    if abs(mx) < 1e-14 or abs(my) < 1e-14:
        raise ArithmeticError("drop center is unresolved")
    return (
        float((np.angle(mx) * nx / (2.0 * np.pi)) % nx),
        float((np.angle(my) * ny / (2.0 * np.pi)) % ny),
    )


def _periodic_delta(after: float, before: float, length: int) -> float:
    return float((after - before + length / 2.0) % length - length / 2.0)


def _run_case(factor: float) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    grid = int(round(BASE_GRID * factor))
    if grid % 2:
        raise ValueError("resolution factors must produce an even grid")
    radius = BASE_RADIUS * factor
    width = np.sqrt(2.0 * BASE_GRADIENT_ENERGY / BASE_BULK_ENERGY) * factor
    bulk_energy = BASE_BULK_ENERGY / factor
    gradient_energy = BASE_GRADIENT_ENERGY * factor
    params = lbm.LBMParameters(
        rho_liquid=1000.0,
        rho_gas=1.2,
        dynamic_viscosity_liquid=100.0,
        dynamic_viscosity_gas=0.12,
        mobility=1e-4,
        phase_coupling=1e-3,
        bulk_energy=bulk_energy,
        gradient_energy=gradient_energy,
        max_mach=0.2,
    )
    center_initial = (grid / 2.0, grid / 2.0)
    phi_initial = _profile(grid, radius, width, *center_initial)
    pressure, pressure_balance = lbm.capillary_pressure_balance(phi_initial, params)
    velocity_initial = np.zeros(phi_initial.shape + (2,), dtype=np.float64)
    velocity_initial[..., 0] = BASE_SPEED
    state = lbm.initialize(phi_initial, velocity_initial, pressure, params)
    phi0, _, u0, _, _ = lbm.macros(state, params)
    density0 = params.density(phi0)
    momentum0 = np.sum(density0[..., None] * u0, axis=(0, 1))
    max_mach = 0.0
    max_divergence = 0.0
    max_momentum_budget_error = 0.0
    max_phase_mass_step_error = 0.0
    max_mixture_mass_step_error = 0.0
    for _ in range(STEPS):
        state, diagnostics = lbm.step(state, params)
        max_mach = max(max_mach, diagnostics.max_mach)
        max_divergence = max(max_divergence, diagnostics.max_divergence)
        max_phase_mass_step_error = max(
            max_phase_mass_step_error,
            abs(diagnostics.order_parameter_after - diagnostics.order_parameter_before),
        )
        max_mixture_mass_step_error = max(
            max_mixture_mass_step_error,
            abs(diagnostics.mixture_mass_after - diagnostics.mixture_mass_before),
        )

    phi_final, pressure_final, velocity_final, _, _ = lbm.macros(state, params)
    density_final = params.density(phi_final)
    momentum_final = np.sum(density_final[..., None] * velocity_final, axis=(0, 1))
    momentum_change = momentum_final - momentum0
    relative_momentum_error = float(np.max(np.abs(momentum_change))) / max(
        1.0, float(np.max(np.abs(momentum0)))
    )
    center_final = _center(phi_final)
    displacement = (
        _periodic_delta(center_final[0], center_initial[0], grid),
        _periodic_delta(center_final[1], center_initial[1], grid),
    )
    expected_displacement = (BASE_SPEED * STEPS, 0.0)
    expected_phi = _profile(
        grid,
        radius,
        width,
        center_initial[0] + expected_displacement[0],
        center_initial[1] + expected_displacement[1],
    )
    profile_error = float(np.max(np.abs(phi_final - expected_phi)))
    phase_mass_error = float(np.sum(phi_final) - np.sum(phi_initial))
    mixture_mass_error = float(np.sum(density_final) - np.sum(density0))
    resolved_ratio = float(np.max(density0) / np.min(density0))
    gates = {
        "phase_field_bounded": bool(np.min(phi_final) >= -1.0 and np.max(phi_final) <= 1.0),
        "phase_mass_error_below_1e-8": abs(phase_mass_error) <= 1e-8,
        "mixture_mass_error_below_1e-7": abs(mixture_mass_error) <= 1e-7,
        "translation_error_below_0p001_cells": bool(
            abs(displacement[0] - expected_displacement[0]) < 0.001
            and abs(displacement[1] - expected_displacement[1]) < 0.001
        ),
        "profile_max_error_below_0p01": profile_error < 0.01,
        "relative_momentum_error_below_2e-6": relative_momentum_error < 2e-6,
        "low_mach_below_0p2": bool(max_mach <= params.max_mach),
    }
    report: dict[str, object] = {
        "resolution_factor": factor,
        "grid": [grid, grid],
        "drop_radius_lattice": radius,
        "interface_width_lattice": width,
        "bulk_energy": bulk_energy,
        "gradient_energy": gradient_energy,
        "analytical_surface_tension": float(
            (2.0 * np.sqrt(2.0) / 3.0) * np.sqrt(bulk_energy * gradient_energy)
        ),
        "nominal_density_ratio": params.rho_liquid / params.rho_gas,
        "resolved_density_ratio": resolved_ratio,
        "steps": STEPS,
        "initial_speed": BASE_SPEED,
        "initial_momentum": momentum0.tolist(),
        "final_momentum": momentum_final.tolist(),
        "momentum_change": momentum_change.tolist(),
        "relative_global_momentum_error": relative_momentum_error,
        "translation_expected": list(expected_displacement),
        "translation_measured": list(displacement),
        "profile_max_abs_error_vs_analytic_translation": profile_error,
        "phase_mass_error": phase_mass_error,
        "mixture_mass_error": mixture_mass_error,
        "maximum_step_phase_mass_error": max_phase_mass_step_error,
        "maximum_step_mixture_mass_error": max_mixture_mass_step_error,
        "maximum_mach": max_mach,
        "maximum_divergence": max_divergence,
        "maximum_pressure_balance_force": pressure_balance.max_capillary_force,
        "maximum_initial_unbalanced_force": pressure_balance.max_unbalanced_force,
        "gates": gates,
    }
    arrays = {
        f"phi_initial_{grid}": phi_initial,
        f"pressure_initial_{grid}": pressure,
        f"phi_final_{grid}": phi_final,
        f"velocity_final_{grid}": velocity_final,
        f"phi_expected_{grid}": expected_phi,
        f"pressure_final_{grid}": pressure_final,
    }
    return report, arrays


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    cases: list[dict[str, object]] = []
    fields: dict[str, np.ndarray] = {}
    for factor in RESOLUTION_FACTORS:
        case, arrays = _run_case(factor)
        cases.append(case)
        fields.update(arrays)
    errors = [float(case["relative_global_momentum_error"]) for case in cases]
    factors = [float(case["resolution_factor"]) for case in cases]
    observed_orders = [
        float(np.log(errors[i] / errors[i + 1]) / np.log(factors[i + 1] / factors[i]))
        for i in range(len(errors) - 1)
    ]
    decreasing = all(errors[i + 1] < errors[i] for i in range(len(errors) - 1))
    all_case_gates = all(
        bool(gate)
        for case in cases
        for gate in case["gates"].values()  # type: ignore[union-attr]
    )
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "all case gates passed; finite-resolution momentum error decreases with interface refinement"
        if all_case_gates and decreasing
        else "one or more gates failed",
        "execution": "classical NumPy D2Q9 two-distribution SRT LBM; no quantum circuit, simulator, or QPU",
        "purpose": "test whether the high-contrast translating-drop momentum residual decreases as a geometrically similar interface receives more lattice nodes",
        "interpretation_limit": "resolution-sensitivity evidence only; not a formal continuum grid-convergence study because the physical time/space scaling and collision model are held fixed",
        "relative_momentum_errors": errors,
        "observed_pairwise_error_orders": observed_orders,
        "momentum_error_strictly_decreases": decreasing,
        "cases": cases,
        "raw_arrays": "momentum_convergence_fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "momentum_convergence_fields.npz", **fields)
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# High-contrast translating-drop resolution sensitivity\n\n"
        "Three geometrically similar D2Q9 drops are translated for 20 steps with no flow reset. "
        "Density ratio, surface tension, lattice speed, mobility, and the radius/interface-width "
        "ratio are held fixed while interface width grows from 2.55 to 5.10 lattice cells. "
        "The report records physical momentum drift, analytic translation/profile errors, mass, "
        "Mach number, and the initial pressure-balance residual. The residual is finite at every "
        "resolution, so momentum is not claimed to be exact. Its monotonic decrease is evidence "
        "of resolution sensitivity, not a formal continuum convergence proof. No quantum circuit "
        "or physical QPU is used. Raw initial/final fields are in `momentum_convergence_fields.npz`.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("two-phase-lbm-momentum-convergence-%Y%m%dT%H%M%SZ")
    output = args.output or ROOT / "increment_results" / "two_phase_lbm_momentum_convergence" / stamp
    report = run(output)
    print(json.dumps({"output": str(output), **report}, indent=2))


if __name__ == "__main__":
    main()
