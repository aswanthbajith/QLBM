"""Static-drop stability check across nominal density ratios for D2Q9 LBM."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm


ROOT = Path(__file__).resolve().parent
GRID_SIZE = 64
DROP_RADIUS = 12.0
AMPLITUDE = 0.9999
STEPS = 200
DENSITY_PAIRS = ((10.0, 1.0), (100.0, 1.0), (1000.0, 1.2))


def _parameters(rho_liquid: float, rho_gas: float) -> lbm.LBMParameters:
    # Keep both bulk kinematic viscosities equal so the test isolates density
    # contrast in the capillary-pressure equilibrium.
    return lbm.LBMParameters(
        rho_liquid=rho_liquid,
        rho_gas=rho_gas,
        dynamic_viscosity_liquid=0.1 * rho_liquid,
        dynamic_viscosity_gas=0.1 * rho_gas,
        mobility=1e-4,
        phase_coupling=1e-3,
        bulk_energy=0.01,
        gradient_energy=0.0325,
        max_mach=0.2,
    )


def _discrete_planar_tension(params: lbm.LBMParameters) -> float:
    x = np.arange(GRID_SIZE, dtype=np.float64)
    interface_scale = np.sqrt(
        2.0 * params.gradient_energy / params.bulk_energy
    )
    row = AMPLITUDE * np.tanh(
        (GRID_SIZE / (2.0 * np.pi * interface_scale))
        * np.cos(2.0 * np.pi * x / GRID_SIZE)
    )
    field = np.broadcast_to(row, (GRID_SIZE, GRID_SIZE)).copy()
    grad_phi = lbm.gradient(field)
    return float(
        params.gradient_energy * np.sum(grad_phi[0, :, 0] ** 2) / 2.0
    )


def _radial_mean_zero_crossing(
    phi: np.ndarray, radial_distance: np.ndarray
) -> float:
    """Estimate the radius where the integer-shell mean of phi crosses zero."""
    shell = np.floor(radial_distance).astype(np.int64)
    means = np.asarray(
        [np.mean(phi[shell == radius]) for radius in range(int(np.max(shell)))],
        dtype=np.float64,
    )
    crossings = np.flatnonzero((means[:-1] >= 0.0) & (means[1:] < 0.0))
    if crossings.size != 1:
        raise AssertionError(
            f"expected one radial-mean interface crossing, found {crossings.size}"
        )
    inner = int(crossings[0])
    return float(inner + means[inner] / (means[inner] - means[inner + 1]))


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    y, x = np.indices((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    x -= GRID_SIZE // 2
    y -= GRID_SIZE // 2
    radial_distance = np.sqrt(x * x + y * y)

    cases: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {"radial_distance": radial_distance}
    for rho_liquid, rho_gas in DENSITY_PAIRS:
        params = _parameters(rho_liquid, rho_gas)
        interface_scale = np.sqrt(
            2.0 * params.gradient_energy / params.bulk_energy
        )
        phi_initial = AMPLITUDE * np.tanh(
            (DROP_RADIUS - radial_distance) / interface_scale
        )
        pressure_initial, pressure_balance = lbm.capillary_pressure_balance(
            phi_initial, params
        )
        velocity_initial = np.zeros(phi_initial.shape + (2,), dtype=np.float64)
        state = lbm.initialize(
            phi_initial,
            velocity_initial,
            pressure=pressure_initial,
            params=params,
        )
        phi0, p0, u0, mu0, force0 = lbm.macros(state, params)
        rho0 = params.density(phi0)
        initial_acceleration_residual = (
            -lbm.gradient(p0) + force0 / rho0[..., None]
        )
        max_initial_acceleration_residual = float(
            np.max(np.abs(initial_acceleration_residual))
        )
        inside = radial_distance < DROP_RADIUS - 3.0 * interface_scale
        outside = radial_distance > DROP_RADIUS + 3.0 * interface_scale
        initial_physical_pressure = lbm.physical_pressure(phi0, p0, params)
        initial_pressure_jump = float(
            np.mean(initial_physical_pressure[inside])
            - np.mean(initial_physical_pressure[outside])
        )
        initial_crossing = _radial_mean_zero_crossing(phi0, radial_distance)
        if float(np.max(np.abs(u0))) > 2e-13:
            raise AssertionError("pressure-balanced initialization did not start at rest")
        max_speed = 0.0
        max_mach = 0.0
        max_phase_mass_error = 0.0
        for _ in range(STEPS):
            state, diagnostics = lbm.step(state, params)
            max_speed = max(max_speed, diagnostics.max_speed)
            max_mach = max(max_mach, diagnostics.max_mach)
            max_phase_mass_error = max(
                max_phase_mass_error,
                abs(
                    diagnostics.order_parameter_after
                    - diagnostics.order_parameter_before
                ),
            )

        phi_final, transformed_pressure, velocity_final, mu_final, force_final = (
            lbm.macros(state, params)
        )
        density_final = params.density(phi_final)
        pressure_hydro_final = lbm.physical_pressure(
            phi_final, transformed_pressure, params
        )
        pressure_jump = float(
            np.mean(pressure_hydro_final[inside])
            - np.mean(pressure_hydro_final[outside])
        )
        final_crossing = _radial_mean_zero_crossing(phi_final, radial_distance)
        sigma = _discrete_planar_tension(params)
        laplace_pressure = sigma / DROP_RADIUS
        relative_laplace_error = abs(pressure_jump - laplace_pressure) / laplace_pressure
        phase_mass_error = float(np.sum(phi_final) - np.sum(phi_initial))
        density_ratio_initial = float(np.max(rho0) / np.min(rho0))
        density_ratio_final = float(
            np.max(density_final) / np.min(density_final)
        )

        bounded = bool(
            float(np.min(phi_final)) >= -1.0
            and float(np.max(phi_final)) <= 1.0
        )
        positive_density = bool(float(np.min(density_final)) > 0.0)
        mass_conserved = bool(abs(phase_mass_error) <= 1e-8)
        low_spurious_velocity = bool(max_speed <= 2e-5 and max_mach <= 1e-3)

        density_label = f"{rho_liquid:g}_over_{rho_gas:g}"
        cases.append(
            {
                "nominal_density_ratio": rho_liquid / rho_gas,
                "initially_resolved_density_ratio": density_ratio_initial,
                "final_resolved_density_ratio": density_ratio_final,
                "kinematic_viscosity_liquid": params.kinematic_viscosity(
                    np.asarray(1.0)
                ).item(),
                "kinematic_viscosity_gas": params.kinematic_viscosity(
                    np.asarray(-1.0)
                ).item(),
                "phase_range_initial": [float(np.min(phi_initial)), float(np.max(phi_initial))],
                "phase_range_final": [float(np.min(phi_final)), float(np.max(phi_final))],
                "steps": STEPS,
                "initial_capillary_balance": pressure_balance.__dict__,
                "maximum_initial_acceleration_residual": max_initial_acceleration_residual,
                "maximum_speed": max_speed,
                "maximum_mach": max_mach,
                "maximum_per_step_phase_mass_error": max_phase_mass_error,
                "total_phase_mass_error": phase_mass_error,
                "bounded_phase_gate_passed": bounded,
                "positive_density_gate_passed": positive_density,
                "phase_mass_gate_passed": mass_conserved,
                "spurious_velocity_gate_passed": low_spurious_velocity,
                "final_hydrodynamic_pressure_jump": pressure_jump,
                "initial_hydrodynamic_pressure_jump": initial_pressure_jump,
                "hydrodynamic_pressure_jump_change": pressure_jump - initial_pressure_jump,
                "relative_pressure_jump_change_from_initial": (
                    pressure_jump - initial_pressure_jump
                ) / abs(initial_pressure_jump),
                "initial_radial_mean_zero_crossing": initial_crossing,
                "final_radial_mean_zero_crossing": final_crossing,
                "radial_mean_zero_crossing_shift": final_crossing - initial_crossing,
                "discrete_planar_sigma_over_radius": laplace_pressure,
                "relative_laplace_pressure_error": relative_laplace_error,
                "laplace_pressure_gate_passed": relative_laplace_error <= 0.05,
            }
        )
        arrays.update(
            {
                f"phi_initial_{density_label}": phi_initial,
                f"transformed_pressure_initial_{density_label}": pressure_initial,
                f"phi_final_{density_label}": phi_final,
                f"hydrodynamic_pressure_initial_{density_label}": initial_physical_pressure,
                f"hydrodynamic_pressure_final_{density_label}": pressure_hydro_final,
                f"transformed_pressure_final_{density_label}": transformed_pressure,
                f"velocity_final_{density_label}": velocity_final,
                f"chemical_potential_final_{density_label}": mu_final,
                f"force_final_{density_label}": force_final,
            }
        )

    all_stable = all(
        bool(item["bounded_phase_gate_passed"])
        and bool(item["positive_density_gate_passed"])
        and bool(item["phase_mass_gate_passed"])
        and bool(item["spurious_velocity_gate_passed"])
        for item in cases
    )
    pressure_failures = [
        float(item["nominal_density_ratio"])
        for item in cases
        if not bool(item["laplace_pressure_gate_passed"])
    ]
    if not pressure_failures:
        status = "bounded static-drop cases passed the declared Laplace-pressure gate"
    else:
        status = (
            "static-drop cases were recorded; Laplace-pressure gate failed for "
            + ", ".join(f"density ratio {ratio:g}" for ratio in pressure_failures)
        )
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "execution": "classical NumPy two-distribution SRT LBM; no quantum circuit, simulator, or QPU",
        "stability_gates_passed_for_all_cases": all_stable,
        "laplace_pressure_failed_nominal_density_ratios": pressure_failures,
        "grid": [GRID_SIZE, GRID_SIZE],
        "drop_radius": DROP_RADIUS,
        "steps_per_case": STEPS,
        "phase_bulk_amplitude": AMPLITUDE,
        "interface_width_scale": float(
            np.sqrt(2.0 * 0.0325 / 0.01)
        ),
        "free_energy_parameters": {"bulk_energy": 0.01, "gradient_energy": 0.0325},
        "density_and_viscosity_pairs": [
            {"rho_liquid": rho_liquid, "rho_gas": rho_gas,
             "eta_liquid": 0.1 * rho_liquid, "eta_gas": 0.1 * rho_gas}
            for rho_liquid, rho_gas in DENSITY_PAIRS
        ],
        "cases": cases,
        "limitations": [
            "static equal-radius drops only; no dynamic high-density-ratio benchmark",
            "one 64x64 lattice spacing; no interface grid convergence",
            "the 0.9999 phase amplitude gives a resolved density ratio below the nominal material ratio",
            "single-relaxation-time periodic LBM only; no filtering, wall wetting, or dam-break validation",
            "pressure initializer balances the resolvable capillary potential and reports its discrete force residual",
            "no Qiskit execution, noisy simulator, or physical QPU result",
            "radial interface-location diagnostic uses an integer-shell mean and linear zero-crossing interpolation",
        ],
        "raw_arrays": "density_ratio_static_drops.npz",
    }
    report_json = json.dumps(report, indent=2) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "density_ratio_static_drops.npz", **arrays)
    (output / "validation.json").write_text(report_json, encoding="utf-8")
    (output / "README.md").write_text(
        "# 64x64 variable-density D2Q9 static-drop check\n\n"
        "Three periodic static drops use nominal material density ratios 10, 100, "
        "and 833.33. Each starts from the least-squares capillary-pressure field "
        "and is evolved for 200 SRT-LBM steps. The report retains the resolved "
        "density ratio from the finite bulk amplitude, initial and final physical "
        "hydrodynamic pressure jumps, an integer-shell radial-mean interface "
        "location, phase/mass bounds, and the initial pressure-balance residual. "
        "This checks one static equilibrium, not high-density dynamic-flow stability "
        "or grid convergence.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-lbm-density-ratio-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_lbm_density_ratio" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "cases": [
                    {
                        "nominal_density_ratio": item["nominal_density_ratio"],
                        "resolved_density_ratio": item["final_resolved_density_ratio"],
                        "max_speed": item["maximum_speed"],
                        "pressure_error": item["relative_laplace_pressure_error"],
                        "phase_range": item["phase_range_final"],
                    }
                    for item in report["cases"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
