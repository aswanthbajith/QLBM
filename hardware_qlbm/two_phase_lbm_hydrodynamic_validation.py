"""Grid-convergence check for the D2Q9 hydrodynamic shear-wave limit.

This verifies the bulk momentum/viscosity limit of the two-distribution LBM.
It is not a two-phase-interface or quantum-hardware validation.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm


ROOT = Path(__file__).resolve().parent
GRID_SIZES = (16, 32, 64)
PHYSICAL_VISCOSITY = 0.1
PHYSICAL_TIME = 0.1
PHYSICAL_VELOCITY_AMPLITUDE = 0.005
PHASE_VALUE = 0.25


def _parameters() -> lbm.LBMParameters:
    return lbm.LBMParameters(
        rho_liquid=1.0,
        rho_gas=1.0,
        dynamic_viscosity_liquid=PHYSICAL_VISCOSITY,
        dynamic_viscosity_gas=PHYSICAL_VISCOSITY,
        mobility=1e-4,
        phase_coupling=1e-3,
        bulk_energy=0.01,
        gradient_energy=0.0325,
        max_mach=0.1,
    )


def _projected_mode(velocity: np.ndarray, sine_mode: np.ndarray) -> float:
    return float(2.0 * np.mean(velocity[..., 0] * sine_mode))


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")

    params = _parameters()
    results: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {}
    for grid_size in GRID_SIZES:
        # Unit-square diffusive scaling: dx=1/N and dt=dx**2. The lattice
        # viscosity therefore equals the physical viscosity used by the
        # analytical shear-wave solution.
        dx = 1.0 / grid_size
        dt = dx * dx
        steps = int(round(PHYSICAL_TIME / dt))
        elapsed_time = steps * dt
        y = np.arange(grid_size, dtype=np.float64) * dx
        sine_mode = np.broadcast_to(
            np.sin(2.0 * np.pi * y)[:, None], (grid_size, grid_size)
        )
        phi = np.full((grid_size, grid_size), PHASE_VALUE, dtype=np.float64)
        velocity = np.zeros((grid_size, grid_size, 2), dtype=np.float64)
        # u_lattice = u_physical * dt/dx = u_physical/N.
        velocity[..., 0] = (
            PHYSICAL_VELOCITY_AMPLITUDE / grid_size
        ) * sine_mode
        initial = lbm.initialize(phi, velocity, params=params)
        initial_phi, _, initial_macro_velocity, _, _ = lbm.macros(initial, params)
        initial_mode = _projected_mode(initial_macro_velocity, sine_mode)

        state = initial
        max_mach = 0.0
        max_divergence = 0.0
        max_step_mass_error = 0.0
        for _ in range(steps):
            state, diagnostics = lbm.step(state, params)
            max_mach = max(max_mach, diagnostics.max_mach)
            max_divergence = max(max_divergence, diagnostics.max_divergence)
            max_step_mass_error = max(
                max_step_mass_error,
                abs(
                    diagnostics.order_parameter_after
                    - diagnostics.order_parameter_before
                ),
            )

        final_phi, _, final_velocity, _, _ = lbm.macros(state, params)
        final_mode = _projected_mode(final_velocity, sine_mode)
        measured_ratio = final_mode / initial_mode
        analytical_ratio = float(
            np.exp(
                -PHYSICAL_VISCOSITY
                * (2.0 * np.pi) ** 2
                * elapsed_time
            )
        )
        relative_error = abs(measured_ratio - analytical_ratio) / abs(
            analytical_ratio
        )
        phase_mass_error = float(np.sum(final_phi) - np.sum(initial_phi))
        density = params.density(final_phi)
        mixture_mass_error = float(np.sum(density) - np.sum(params.density(initial_phi)))
        if relative_error > 0.03:
            raise AssertionError(
                f"{grid_size}x{grid_size} shear-wave error {relative_error:.3%} exceeds 3%"
            )
        if abs(phase_mass_error) > 1e-10 or abs(mixture_mass_error) > 1e-10:
            raise AssertionError("uniform-phase shear wave failed global mass conservation")
        if max_mach > params.max_mach:
            raise AssertionError("shear-wave run exceeded the configured low-Mach bound")

        result: dict[str, object] = {
            "grid": [grid_size, grid_size],
            "dx": dx,
            "dt": dt,
            "steps": steps,
            "elapsed_physical_time": elapsed_time,
            "initial_projected_physical_velocity_amplitude": initial_mode * grid_size,
            "final_projected_physical_velocity_amplitude": final_mode * grid_size,
            "measured_amplitude_ratio": measured_ratio,
            "analytical_amplitude_ratio": analytical_ratio,
            "relative_amplitude_error": relative_error,
            "maximum_mach": max_mach,
            "maximum_divergence": max_divergence,
            "phase_mass_error": phase_mass_error,
            "mixture_mass_error": mixture_mass_error,
            "maximum_per_step_phase_mass_error": max_step_mass_error,
        }
        results.append(result)
        arrays[f"velocity_final_{grid_size}"] = final_velocity
        arrays[f"phi_final_{grid_size}"] = final_phi

    errors = [float(item["relative_amplitude_error"]) for item in results]
    observed_orders = [
        float(np.log(errors[index] / errors[index + 1]) / np.log(2.0))
        for index in range(len(errors) - 1)
    ]
    if not all(errors[index] > errors[index + 1] for index in range(len(errors) - 1)):
        raise AssertionError("shear-wave error did not decrease under grid refinement")
    if not all(1.7 <= order <= 2.3 for order in observed_orders):
        raise AssertionError(f"observed shear-wave convergence order is unexpected: {observed_orders}")

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "D2Q9 shear-wave viscosity limit converged against an analytical Navier-Stokes reference",
        "execution": "classical NumPy two-distribution SRT LBM; no quantum circuit, simulator, or QPU",
        "model_scope": "bulk hydrodynamic limit with uniform composition; not interface validation",
        "scaling": {
            "domain": "unit periodic square",
            "spatial_spacing": "dx=1/N",
            "time_step": "dt=dx^2 (diffusive scaling)",
            "physical_viscosity": PHYSICAL_VISCOSITY,
            "physical_time_target": PHYSICAL_TIME,
            "physical_velocity_amplitude": PHYSICAL_VELOCITY_AMPLITUDE,
            "phase_value": PHASE_VALUE,
            "lattice_tau_flow": float(params.tau_flow(np.asarray(PHASE_VALUE))),
        },
        "reference_solution": "u_x(y,t)=U0*exp(-nu*(2*pi)^2*t)*sin(2*pi*y), u_y=0",
        "grid_results": results,
        "observed_spatial_orders": observed_orders,
        "limitations": [
            "equal-density constant-composition shear flow only",
            "does not validate capillary forces, variable-density interfaces, wetting, or a dam-break",
            "analytical Navier-Stokes comparison is not a physical QPU result",
        ],
        "raw_arrays": "shear_wave_fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "shear_wave_fields.npz", **arrays)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# D2Q9 shear-wave viscosity validation\n\n"
        "This experiment evolves a uniform-composition periodic shear wave on a unit square. "
        "It uses dx=1/N and diffusive scaling dt=dx², then compares the projected velocity "
        "amplitude with the analytical incompressible Navier–Stokes exponential. The report "
        "records mass, divergence, Mach, and grid-convergence checks. This validates the "
        "bulk hydrodynamic/viscosity limit only; it is not evidence for interface physics, "
        "high-density-ratio stability, quantum hardware, or QPU execution.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-lbm-shear-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_lbm_hydrodynamic" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "grid_relative_errors": [
                    item["relative_amplitude_error"]
                    for item in report["grid_results"]
                ],
                "observed_spatial_orders": report["observed_spatial_orders"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
