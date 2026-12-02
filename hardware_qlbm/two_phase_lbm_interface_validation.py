"""Bounded planar/static-drop validation for the kinetic D2Q9 backend."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm


ROOT = Path(__file__).resolve().parent
GRID_SIZE = 64
DROP_RADIUS = 12.0
AMPLITUDE = 0.99
STEPS = 200
CHECKPOINTS = (1, 5, 10, 20, 50, 100, 150, 200)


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


def _planar_discrete_surface_tension(params: lbm.LBMParameters) -> float:
    x = np.arange(GRID_SIZE, dtype=np.float64)
    interface_scale = np.sqrt(
        2.0 * params.gradient_energy / params.bulk_energy
    )
    amplitude = GRID_SIZE / (2.0 * np.pi * interface_scale)
    row = AMPLITUDE * np.tanh(
        amplitude * np.cos(2.0 * np.pi * x / GRID_SIZE)
    )
    field = np.broadcast_to(row, (GRID_SIZE, GRID_SIZE)).copy()
    grad_phi = lbm.gradient(field)
    # Mechanical tension for the Korteweg stress is kappa*integral((dphi/dx)^2 dx).
    # The periodic slab has two interfaces, hence divide the per-row sum by two.
    return float(
        params.gradient_energy * np.sum(grad_phi[0, :, 0] ** 2) / 2.0
    )


def _zero_crossings(row: np.ndarray) -> list[float]:
    values = np.asarray(row, dtype=np.float64)
    roots: list[float] = []
    for index, value in enumerate(values):
        next_index = (index + 1) % len(values)
        next_value = values[next_index]
        if value * next_value < 0.0:
            fraction = abs(value) / (abs(value) + abs(next_value))
            roots.append(index + fraction)
    return roots


def _run_planar_interface(
    params: lbm.LBMParameters,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    interface_scale = np.sqrt(
        2.0 * params.gradient_energy / params.bulk_energy
    )
    x = np.arange(GRID_SIZE, dtype=np.float64)
    amplitude = GRID_SIZE / (2.0 * np.pi * interface_scale)
    row = AMPLITUDE * np.tanh(
        amplitude * np.cos(2.0 * np.pi * x / GRID_SIZE)
    )
    phi_initial = np.broadcast_to(row, (GRID_SIZE, GRID_SIZE)).copy()
    velocity = np.zeros((GRID_SIZE, GRID_SIZE, 2), dtype=np.float64)
    state = lbm.initialize(phi_initial, velocity, params=params)
    initial_crossings = _zero_crossings(phi_initial[GRID_SIZE // 2])
    maximum_speed = 0.0
    maximum_mass_error = 0.0
    for _step_index in range(STEPS):
        state, diagnostics = lbm.step(state, params)
        maximum_speed = max(maximum_speed, diagnostics.max_speed)
        maximum_mass_error = max(
            maximum_mass_error,
            abs(diagnostics.order_parameter_after - diagnostics.order_parameter_before),
        )
    phi_final, _, velocity_final, _, _ = lbm.macros(state, params)
    final_crossings = _zero_crossings(phi_final[GRID_SIZE // 2])
    if len(initial_crossings) != 2 or len(final_crossings) != 2:
        raise AssertionError("periodic planar slab must retain two interface crossings")
    crossing_shift = max(
        abs(final - initial)
        for final, initial in zip(final_crossings, initial_crossings)
    )
    phase_mass_error = float(np.sum(phi_final) - np.sum(phi_initial))
    if maximum_speed > 1e-12:
        raise AssertionError(f"planar kinetic interface generated speed {maximum_speed:.3e}")
    if crossing_shift > 1e-10:
        raise AssertionError(f"planar kinetic interface moved by {crossing_shift:.3e}")
    if abs(phase_mass_error) > 1e-9 or maximum_mass_error > 1e-10:
        raise AssertionError("planar kinetic interface failed phase-mass conservation")
    metrics: dict[str, object] = {
        "grid": [GRID_SIZE, GRID_SIZE],
        "steps": STEPS,
        "initial_crossings": initial_crossings,
        "final_crossings": final_crossings,
        "maximum_crossing_shift": crossing_shift,
        "maximum_speed": maximum_speed,
        "maximum_per_step_phase_mass_error": maximum_mass_error,
        "total_phase_mass_error": phase_mass_error,
        "maximum_phase_change": float(np.max(np.abs(phi_final - phi_initial))),
        "final_phase_range": [float(np.min(phi_final)), float(np.max(phi_final))],
    }
    arrays = {
        "planar_phi_initial": phi_initial,
        "planar_phi_final": phi_final,
        "planar_velocity_final": velocity_final,
    }
    return metrics, arrays


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    params = parameters()
    planar_metrics, arrays = _run_planar_interface(params)
    y, x = np.indices((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    x = x - GRID_SIZE // 2
    y = y - GRID_SIZE // 2
    radial_distance = np.sqrt(x * x + y * y)
    interface_scale = np.sqrt(
        2.0 * params.gradient_energy / params.bulk_energy
    )
    initial_phi = AMPLITUDE * np.tanh(
        (DROP_RADIUS - radial_distance) / interface_scale
    )
    initial_velocity = np.zeros((GRID_SIZE, GRID_SIZE, 2), dtype=np.float64)
    pressure, pressure_balance = lbm.capillary_pressure_balance(initial_phi, params)
    state = lbm.initialize(
        initial_phi,
        initial_velocity,
        pressure=pressure,
        params=params,
    )
    initial_macro_velocity = lbm.macros(state, params)[2]
    if float(np.max(np.abs(initial_macro_velocity))) > 2e-14:
        raise AssertionError("capillary pressure initializer did not start at rest")

    inside = radial_distance < DROP_RADIUS - 3.0 * interface_scale
    outside = radial_distance > DROP_RADIUS + 3.0 * interface_scale
    if not np.any(inside) or not np.any(outside):
        raise AssertionError("static-drop pressure masks need samples in both bulk phases")
    history: list[dict[str, object]] = []
    maximum_speed = 0.0
    maximum_mach = 0.0
    maximum_mass_error = 0.0
    for step_index in range(1, STEPS + 1):
        state, diagnostics = lbm.step(state, params)
        maximum_speed = max(maximum_speed, diagnostics.max_speed)
        maximum_mach = max(maximum_mach, diagnostics.max_mach)
        maximum_mass_error = max(
            maximum_mass_error,
            abs(diagnostics.order_parameter_after - diagnostics.order_parameter_before),
        )
        if step_index in CHECKPOINTS:
            phi, p, velocity, chemical_pot, force = lbm.macros(state, params)
            history.append(
                {
                    "step": step_index,
                    "pressure_jump_inside_minus_outside": float(
                        np.mean(p[inside]) - np.mean(p[outside])
                    ),
                    "maximum_speed": float(
                        np.max(np.linalg.norm(velocity, axis=-1))
                    ),
                    "maximum_divergence": diagnostics.max_divergence,
                    "phi_range": [float(np.min(phi)), float(np.max(phi))],
                }
            )

    final_phi, final_pressure, final_velocity, final_mu, final_force = lbm.macros(
        state, params
    )
    pressure_jump = float(
        np.mean(final_pressure[inside]) - np.mean(final_pressure[outside])
    )
    sigma_discrete = _planar_discrete_surface_tension(params)
    laplace_estimate = sigma_discrete / DROP_RADIUS
    tail_pressure = [
        float(item["pressure_jump_inside_minus_outside"])
        for item in history
        if int(item["step"]) >= 50
    ]
    checkpoint_pressure = [
        float(item["pressure_jump_inside_minus_outside"]) for item in history
    ]
    tail_pressure_spread = (max(tail_pressure) - min(tail_pressure)) / float(
        np.mean(tail_pressure)
    )
    relative_laplace_error = abs(pressure_jump - laplace_estimate) / laplace_estimate
    phase_mass_error = float(np.sum(final_phi) - np.sum(initial_phi))

    if np.min(final_phi) < -1.0 or np.max(final_phi) > 1.0:
        raise AssertionError("the bounded static-drop run left [-1, 1]")
    if abs(phase_mass_error) > 1e-9:
        raise AssertionError("the static-drop run violated global phase-mass conservation")
    if maximum_speed > 5e-5 or maximum_mach > 1e-4:
        raise AssertionError("static-drop spurious-current level exceeded the declared gate")
    if relative_laplace_error > 0.05:
        raise AssertionError(
            f"drop pressure differs from discrete Korteweg sigma/R by {relative_laplace_error:.3%}"
        )
    if tail_pressure_spread > 0.01:
        raise AssertionError(
            f"late pressure jump did not settle: relative spread {tail_pressure_spread:.3%}"
        )

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "bounded periodic D2Q9 planar-interface and static-drop runs completed 200 timesteps",
        "execution": "classical NumPy two-distribution SRT LBM; no quantum circuit, simulator, or QPU",
        "grid": [GRID_SIZE, GRID_SIZE],
        "steps": STEPS,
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
            "interface_scale": interface_scale,
            "drop_radius": DROP_RADIUS,
            "bulk_amplitude": AMPLITUDE,
        },
        "pressure_initialization": pressure_balance.__dict__,
        "planar_interface": planar_metrics,
        "planar_discrete_korteweg_surface_tension": sigma_discrete,
        "sharp_laplace_pressure_estimate": laplace_estimate,
        "final_pressure_jump_inside_minus_outside": pressure_jump,
        "relative_pressure_error_to_discrete_sigma_over_radius": relative_laplace_error,
        "late_pressure_jump_relative_spread": tail_pressure_spread,
        "maximum_speed_over_run": maximum_speed,
        "maximum_mach_over_run": maximum_mach,
        "maximum_per_step_phase_mass_error": maximum_mass_error,
        "total_phase_mass_error": phase_mass_error,
        "final_phase_range": [float(np.min(final_phi)), float(np.max(final_phi))],
        "pressure_and_flow_checkpoints": history,
        "scope_limitations": [
            "one density-ratio-1 static drop and one lattice resolution; no spatial-convergence claim",
            "the pressure initializer solves the resolvable pressure-gradient component; null-mode force residual is reported",
            "single-relaxation-time periodic LBM only; no wall wetting, dynamic dam break, or high-density-ratio stability",
            "this does not validate Qiskit finite-shot feedback or physical QPU execution",
        ],
        "raw_arrays": "static_drop_64.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "static_drop_64.npz",
        **arrays,
        phi_initial=initial_phi,
        pressure_initial=pressure,
        capillary_force_initial=lbm._hydrodynamic_force(
            initial_phi,
            np.zeros_like(initial_phi),
            initial_velocity,
            lbm.chemical_potential(initial_phi, params),
            params,
        ),
        phi_final=final_phi,
        pressure_final=final_pressure,
        velocity_final=final_velocity,
        chemical_potential_final=final_mu,
        force_final=final_force,
        radius_field=radial_distance,
        pressure_checkpoint_steps=np.asarray([item["step"] for item in history]),
        pressure_checkpoint_jumps=np.asarray(checkpoint_pressure),
    )
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# 64x64 bounded D2Q9 static-drop check\n\n"
        "The report records a 200-step stationary planar slab and a 200-step periodic "
        "two-distribution SRT LBM static drop. "
        "The initial pressure comes from `capillary_pressure_balance`, which solves "
        "the resolvable part of the D2Q9 discrete pressure-gradient equation and "
        "reports force in its discrete nullspace. Phase values are not clipped. "
        "The observed drop pressure is compared with `sigma/R` using the mechanical "
        "surface tension measured from the same D2Q9 planar gradient stencil. This "
        "is one equal-density, one-resolution static case; it is not a converged "
        "high-contrast, wetting, dam-break, or QPU validation.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("two-phase-lbm-interface-%Y%m%dT%H%M%SZ")
    output = ROOT / "increment_results" / "two_phase_lbm_interface" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "status": report["status"],
                "final_pressure_jump": report["final_pressure_jump_inside_minus_outside"],
                "discrete_sigma_over_radius": report["sharp_laplace_pressure_estimate"],
                "relative_laplace_error": report[
                    "relative_pressure_error_to_discrete_sigma_over_radius"
                ],
                "pressure_tail_spread": report["late_pressure_jump_relative_spread"],
                "maximum_speed": report["maximum_speed_over_run"],
                "phase_range": report["final_phase_range"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
