"""High-density-ratio static-drop pressure under interface refinement.

Geometrically similar circular drops are initialized from the D2Q9 discrete
capillary-pressure balance and evolved without velocity resets. This is a
resolution-sensitivity experiment; the lattice time/space mapping is not
changed, so it is not presented as formal continuum convergence.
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
AMPLITUDE = 0.9999
STEPS = 200
RESOLUTION_FACTORS = (1, 1.5, 2)


def _parameters(factor: float) -> lbm.LBMParameters:
    return lbm.LBMParameters(
        rho_liquid=1000.0,
        rho_gas=1.2,
        dynamic_viscosity_liquid=100.0,
        dynamic_viscosity_gas=0.12,
        mobility=1e-4,
        phase_coupling=1e-3,
        bulk_energy=BASE_BULK_ENERGY / factor,
        gradient_energy=BASE_GRADIENT_ENERGY * factor,
        max_mach=0.2,
    )


def _planar_tension(
    grid: int, amplitude: float, params: lbm.LBMParameters
) -> float:
    width = np.sqrt(2.0 * params.gradient_energy / params.bulk_energy)
    x = np.arange(grid, dtype=np.float64)
    row = amplitude * np.tanh((grid / (2.0 * np.pi * width)) * np.cos(2.0 * np.pi * x / grid))
    field = np.broadcast_to(row, (grid, grid)).copy()
    grad_phi = lbm.gradient(field)
    # Periodic slab profile contains two interfaces.
    return float(params.gradient_energy * np.sum(grad_phi[0, :, 0] ** 2) / 2.0)


def _radial_crossing(phi: np.ndarray, radius_field: np.ndarray) -> float:
    shell = np.floor(radius_field).astype(np.int64)
    shell_ids = np.arange(int(np.max(shell)), dtype=np.int64)
    means = np.asarray([np.mean(phi[shell == i]) for i in shell_ids])
    crossings = np.flatnonzero((means[:-1] >= 0.0) & (means[1:] < 0.0))
    if crossings.size != 1:
        raise ArithmeticError(f"expected one radial interface crossing; found {crossings.size}")
    i = int(crossings[0])
    return float(i + means[i] / (means[i] - means[i + 1]))


def _run_case(factor: float) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    grid = int(round(BASE_GRID * factor))
    radius = BASE_RADIUS * factor
    params = _parameters(factor)
    width = np.sqrt(2.0 * params.gradient_energy / params.bulk_energy)
    y, x = np.indices((grid, grid), dtype=np.float64)
    x -= grid // 2
    y -= grid // 2
    radius_field = np.sqrt(x * x + y * y)
    phi_initial = AMPLITUDE * np.tanh((radius - radius_field) / width)
    pressure_initial, pressure_balance = lbm.capillary_pressure_balance(phi_initial, params)
    zero_velocity = np.zeros(phi_initial.shape + (2,), dtype=np.float64)
    state = lbm.initialize(phi_initial, zero_velocity, pressure_initial, params)
    phi0, p0, u0, _mu0, _force0 = lbm.macros(state, params)
    if float(np.max(np.abs(u0))) > 2e-13:
        raise AssertionError("pressure-balanced initialization did not start at rest")

    inside = radius_field < radius - 3.0 * width
    outside = radius_field > radius + 3.0 * width
    if not np.any(inside) or not np.any(outside):
        raise ValueError(f"grid {grid} has no bulk pressure samples")

    pressure_initial_hydro = lbm.physical_pressure(phi0, p0, params)
    initial_jump = float(
        np.mean(pressure_initial_hydro[inside]) - np.mean(pressure_initial_hydro[outside])
    )
    initial_crossing = _radial_crossing(phi0, radius_field)
    max_speed = 0.0
    max_mach = 0.0
    max_phase_mass_step_error = 0.0
    max_mixture_mass_step_error = 0.0
    history: list[dict[str, float]] = []
    for step_index in range(1, STEPS + 1):
        state, diagnostics = lbm.step(state, params)
        max_speed = max(max_speed, diagnostics.max_speed)
        max_mach = max(max_mach, diagnostics.max_mach)
        max_phase_mass_step_error = max(
            max_phase_mass_step_error,
            abs(diagnostics.order_parameter_after - diagnostics.order_parameter_before),
        )
        max_mixture_mass_step_error = max(
            max_mixture_mass_step_error,
            abs(diagnostics.mixture_mass_after - diagnostics.mixture_mass_before),
        )
        if step_index in (50, 100, 150, STEPS):
            phi_checkpoint, pressure_checkpoint, velocity_checkpoint, _, _ = lbm.macros(state, params)
            hydro_checkpoint = lbm.physical_pressure(phi_checkpoint, pressure_checkpoint, params)
            history.append(
                {
                    "step": float(step_index),
                    "pressure_jump": float(
                        np.mean(hydro_checkpoint[inside]) - np.mean(hydro_checkpoint[outside])
                    ),
                    "max_speed": float(np.max(np.linalg.norm(velocity_checkpoint, axis=-1))),
                    "min_phi": float(np.min(phi_checkpoint)),
                    "max_phi": float(np.max(phi_checkpoint)),
                }
            )

    phi_final, pressure_final, velocity_final, mu_final, force_final = lbm.macros(state, params)
    density_initial = params.density(phi0)
    density_final = params.density(phi_final)
    hydro_final = lbm.physical_pressure(phi_final, pressure_final, params)
    final_jump = float(np.mean(hydro_final[inside]) - np.mean(hydro_final[outside]))
    crossing_final = _radial_crossing(phi_final, radius_field)
    phase_mass_error = float(np.sum(phi_final) - np.sum(phi_initial))
    mixture_mass_error = float(np.sum(density_final) - np.sum(density_initial))
    sigma = _planar_tension(grid, AMPLITUDE, params)
    laplace = sigma / radius
    laplace_error = abs(final_jump - laplace) / abs(laplace)
    initial_ratio = float(np.max(density_initial) / np.min(density_initial))
    final_ratio = float(np.max(density_final) / np.min(density_final))
    pressure_history_values = [item["pressure_jump"] for item in history]
    pressure_tail_spread = float(
        (max(pressure_history_values) - min(pressure_history_values))
        / max(abs(float(np.mean(pressure_history_values))), 1e-30)
    )
    gates = {
        "phase_field_bounded": bool(np.min(phi_final) >= -1.0 and np.max(phi_final) <= 1.0),
        "phase_mass_error_below_1e-8": bool(abs(phase_mass_error) <= 1e-8),
        "mixture_mass_error_below_1e-6": bool(abs(mixture_mass_error) <= 1e-6),
        "spurious_speed_below_2e-5": bool(max_speed <= 2e-5),
        "pressure_jump_within_5pct_of_discrete_sigma_over_R": bool(laplace_error <= 0.05),
    }
    report: dict[str, object] = {
        "resolution_factor": factor,
        "grid": [grid, grid],
        "drop_radius_lattice": radius,
        "interface_width_lattice": width,
        "bulk_energy": params.bulk_energy,
        "gradient_energy": params.gradient_energy,
        "analytical_surface_tension": float(
            (2.0 * np.sqrt(2.0) / 3.0)
            * np.sqrt(params.bulk_energy * params.gradient_energy)
        ),
        "discrete_planar_surface_tension": sigma,
        "nominal_density_ratio": params.rho_liquid / params.rho_gas,
        "initially_resolved_density_ratio": initial_ratio,
        "final_resolved_density_ratio": final_ratio,
        "phase_amplitude": AMPLITUDE,
        "steps": STEPS,
        "initial_pressure_jump": initial_jump,
        "final_pressure_jump": final_jump,
        "pressure_jump_change": final_jump - initial_jump,
        "relative_pressure_jump_change_from_initial": (final_jump - initial_jump) / abs(initial_jump),
        "discrete_laplace_pressure_sigma_over_R": laplace,
        "relative_laplace_pressure_error": laplace_error,
        "radial_mean_zero_crossing_initial": initial_crossing,
        "radial_mean_zero_crossing_final": crossing_final,
        "radial_mean_zero_crossing_shift": crossing_final - initial_crossing,
        "phase_mass_error": phase_mass_error,
        "mixture_mass_error": mixture_mass_error,
        "maximum_step_phase_mass_error": max_phase_mass_step_error,
        "maximum_step_mixture_mass_error": max_mixture_mass_step_error,
        "maximum_speed": max_speed,
        "maximum_mach": max_mach,
        "initial_pressure_balance": pressure_balance.__dict__,
        "late_pressure_jump_relative_spread": pressure_tail_spread,
        "pressure_history": history,
        "gates": gates,
    }
    arrays = {
        f"radial_distance_{grid}": radius_field,
        f"phi_initial_{grid}": phi_initial,
        f"phi_final_{grid}": phi_final,
        f"pressure_initial_{grid}": pressure_initial,
        f"pressure_final_{grid}": pressure_final,
        f"hydrodynamic_pressure_initial_{grid}": pressure_initial_hydro,
        f"hydrodynamic_pressure_final_{grid}": hydro_final,
        f"velocity_final_{grid}": velocity_final,
        f"chemical_potential_final_{grid}": mu_final,
        f"force_final_{grid}": force_final,
    }
    return report, arrays


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    cases: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {}
    for factor in RESOLUTION_FACTORS:
        case, fields = _run_case(factor)
        cases.append(case)
        arrays.update(fields)
    pressure_errors = [float(case["relative_laplace_pressure_error"]) for case in cases]
    resolution_factors = [float(case["resolution_factor"]) for case in cases]
    pressure_decreases = all(
        pressure_errors[i + 1] < pressure_errors[i]
        for i in range(len(pressure_errors) - 1)
    )
    all_stability_gates = all(
        bool(case["gates"][gate])
        for case in cases
        for gate in (
            "phase_field_bounded",
            "phase_mass_error_below_1e-8",
            "mixture_mass_error_below_1e-6",
            "spurious_speed_below_2e-5",
        )
    )
    pressure_gates = [bool(case["gates"]["pressure_jump_within_5pct_of_discrete_sigma_over_R"]) for case in cases]
    if all_stability_gates and all(pressure_gates):
        status = "all high-density static-drop and Laplace-pressure gates passed"
    elif all_stability_gates and pressure_decreases:
        status = "bounded static drops; pressure error decreases with interface resolution but the declared 5% gate is not met at every resolution"
    else:
        status = "one or more stability or pressure gates failed"
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "execution": "classical NumPy two-distribution SRT LBM; no quantum circuit, simulator, or QPU",
        "purpose": "measure high-density static-drop Laplace pressure and pressure drift under geometrically similar interface refinement",
        "interpretation_limit": "resolution-sensitivity experiment, not formal continuum convergence; dt/dx scaling and collision model are fixed",
        "steps_per_case": STEPS,
        "relative_laplace_pressure_errors": pressure_errors,
        "pressure_error_strictly_decreases": pressure_decreases,
        "pressure_gates_passed_by_resolution": pressure_gates,
        "all_stability_gates_passed": all_stability_gates,
        "cases": cases,
        "limitations": [
            "one material density pair (1000, 1.2), with resolved contrast below nominal because bulk phase amplitude is 0.9999",
            "periodic static circular drops only; no capillary-driven flow, wetting, or dam-break comparison",
            "pressure jump is averaged over radial masks separated from the diffuse interface by three interface widths",
            "no Qiskit circuit, finite-shot simulator, noisy backend, or physical QPU result",
        ],
        "raw_arrays": "pressure_resolution_fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "pressure_resolution_fields.npz", **arrays)
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# High-density static-drop pressure resolution sensitivity\n\n"
        "A nominal 833.33:1 density pair is tested on 64², 96², and 128² grids with "
        "geometrically similar radius-12 drops at each resolution. Bulk and gradient "
        "free-energy parameters are rescaled to hold analytical surface tension and "
        "radius/interface-width ratio fixed. Each pressure-balanced drop evolves for "
        "200 periodic SRT-LBM steps. Reports include resolved density ratio, initial "
        "and final physical pressure jumps, discrete planar `sigma/R`, radial-shell "
        "crossing, mass, phase bounds, and spurious velocity. This is a resolution "
        "sensitivity study, not formal continuum convergence, capillary-driven flow, "
        "or physical QPU evidence. Raw fields are in `pressure_resolution_fields.npz`.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("two-phase-lbm-pressure-resolution-%Y%m%dT%H%M%SZ")
    output = args.output or ROOT / "increment_results" / "two_phase_lbm_pressure_resolution" / stamp
    report = run(output)
    print(json.dumps({"output": str(output), **report}, indent=2))


if __name__ == "__main__":
    main()
