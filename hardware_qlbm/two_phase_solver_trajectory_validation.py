"""Ten-step continuum NSCH trajectory against the independent small-grid oracle.

This verifies the coupled explicit phase/momentum/projection timestep over a
trajectory on the largest grid supported by the scalar direct-DFT reference.
It is a smooth-field implementation cross-check, not an interface-resolved
physical benchmark.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_reference as reference
import two_phase_solver as solver


ROOT = Path(__file__).resolve().parent
GRID = 4
STEPS = 10
DENSITY_PAIRS = ((1.0, 1.0), (10.0, 1.0), (100.0, 1.0), (1000.0, 1.2))
KINEMATIC_VISCOSITY = 0.01
DT = 1e-5
GRAVITY = (0.0, -0.003)
TOLERANCES = {
    "phase_max_abs": 1e-12,
    "velocity_max_abs": 2e-10,
    "pressure_max_abs": 2e-9,
}


def _initial_fields() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((GRID, GRID), dtype=np.float64)
    angle_x = 2.0 * np.pi * x / GRID
    angle_y = 2.0 * np.pi * y / GRID
    phi = 0.15 + 0.02 * np.cos(angle_x) * np.sin(angle_y)
    velocity = np.empty((GRID, GRID, 2), dtype=np.float64)
    velocity[..., 0] = 0.003 * np.sin(angle_x) * np.cos(angle_y)
    velocity[..., 1] = -0.003 * np.cos(angle_x) * np.sin(angle_y)
    return phi, velocity


def _parameters(rho_liquid: float, rho_gas: float) -> solver.TwoPhaseParameters:
    return solver.TwoPhaseParameters(
        rho_liquid=rho_liquid,
        rho_gas=rho_gas,
        viscosity_liquid=KINEMATIC_VISCOSITY * rho_liquid,
        viscosity_gas=KINEMATIC_VISCOSITY * rho_gas,
        mobility=1e-4,
        bulk_energy=0.02,
        gradient_energy=0.005,
        dt=DT,
        gravity=GRAVITY,
        pressure_tolerance=1e-10,
        pressure_max_iterations=500,
    )


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")

    phi_initial, velocity_initial = _initial_fields()
    n_cases = len(DENSITY_PAIRS)
    phi_vectorized = np.empty((n_cases, STEPS + 1, GRID, GRID), dtype=np.float64)
    phi_reference = np.empty_like(phi_vectorized)
    velocity_vectorized = np.empty((n_cases, STEPS + 1, GRID, GRID, 2), dtype=np.float64)
    velocity_reference = np.empty_like(velocity_vectorized)
    pressure_vectorized = np.empty_like(phi_vectorized)
    pressure_reference = np.empty_like(phi_reference)
    max_divergence = np.zeros((n_cases, STEPS), dtype=np.float64)
    pressure_residual = np.zeros((n_cases, STEPS), dtype=np.float64)
    phase_mass_error = np.zeros((n_cases, STEPS), dtype=np.float64)
    mixture_mass_error = np.zeros((n_cases, STEPS), dtype=np.float64)
    cases: list[dict[str, object]] = []

    for case_index, (rho_liquid, rho_gas) in enumerate(DENSITY_PAIRS):
        params = _parameters(rho_liquid, rho_gas)
        vectorized = solver.TwoPhaseState(
            phi=phi_initial.copy(),
            velocity=velocity_initial.copy(),
            pressure=np.zeros((GRID, GRID), dtype=np.float64),
        )
        scalar = solver.TwoPhaseState(
            phi=phi_initial.copy(),
            velocity=velocity_initial.copy(),
            pressure=np.zeros((GRID, GRID), dtype=np.float64),
        )
        phi_vectorized[case_index, 0] = vectorized.phi
        phi_reference[case_index, 0] = scalar.phi
        velocity_vectorized[case_index, 0] = vectorized.velocity
        velocity_reference[case_index, 0] = scalar.velocity
        pressure_vectorized[case_index, 0] = vectorized.pressure
        pressure_reference[case_index, 0] = scalar.pressure
        max_errors = {key: 0.0 for key in TOLERANCES}
        max_reference_divergence = 0.0
        max_mass_error = 0.0
        case_steps: list[dict[str, object]] = []

        for step_index in range(STEPS):
            vectorized, diagnostics = solver.step(vectorized, params)
            scalar, scalar_diagnostics = reference.step(scalar, params)
            if vectorized.step != step_index + 1 or scalar.step != step_index + 1:
                raise AssertionError("solver and scalar-reference step counters diverged")
            errors = {
                "phase_max_abs": float(np.max(np.abs(vectorized.phi - scalar.phi))),
                "velocity_max_abs": float(
                    np.max(np.abs(vectorized.velocity - scalar.velocity))
                ),
                "pressure_max_abs": float(
                    np.max(np.abs(vectorized.pressure - scalar.pressure))
                ),
            }
            for name, error in errors.items():
                max_errors[name] = max(max_errors[name], error)
                if error > TOLERANCES[name]:
                    raise AssertionError(
                        f"ratio {rho_liquid / rho_gas:g}, step {step_index + 1}: "
                        f"{name} error {error:.3e} exceeds {TOLERANCES[name]:.3e}"
                    )
            if not (
                np.isfinite(vectorized.phi).all()
                and np.isfinite(vectorized.velocity).all()
                and np.isfinite(vectorized.pressure).all()
            ):
                raise AssertionError("vectorized trajectory produced a non-finite field")
            if float(np.max(np.abs(vectorized.phi))) > 1.0:
                raise AssertionError("vectorized trajectory left the phase interval")

            step_phase_mass_error = abs(
                diagnostics.phase_mass_after - diagnostics.phase_mass_before
            )
            step_mixture_mass_error = abs(
                diagnostics.mixture_mass_after - diagnostics.mixture_mass_before
            )
            phase_mass_error[case_index, step_index] = step_phase_mass_error
            mixture_mass_error[case_index, step_index] = step_mixture_mass_error
            max_mass_error = max(
                max_mass_error, step_phase_mass_error, step_mixture_mass_error
            )
            max_divergence[case_index, step_index] = diagnostics.max_divergence
            pressure_residual[case_index, step_index] = diagnostics.pressure_residual
            max_reference_divergence = max(
                max_reference_divergence, scalar_diagnostics.max_divergence
            )
            if diagnostics.max_divergence > 1e-10:
                raise AssertionError("vectorized pressure projection exceeded divergence gate")

            phi_vectorized[case_index, step_index + 1] = vectorized.phi
            phi_reference[case_index, step_index + 1] = scalar.phi
            velocity_vectorized[case_index, step_index + 1] = vectorized.velocity
            velocity_reference[case_index, step_index + 1] = scalar.velocity
            pressure_vectorized[case_index, step_index + 1] = vectorized.pressure
            pressure_reference[case_index, step_index + 1] = scalar.pressure
            case_steps.append({
                "step": step_index + 1,
                "max_abs_difference": errors,
                "max_divergence": diagnostics.max_divergence,
                "pressure_residual": diagnostics.pressure_residual,
                "phase_mass_error": step_phase_mass_error,
                "mixture_mass_error": step_mixture_mass_error,
            })

        cases.append({
            "reference_densities_liquid_gas": [rho_liquid, rho_gas],
            "density_ratio": rho_liquid / rho_gas,
            "dynamic_viscosities_liquid_gas": [
                KINEMATIC_VISCOSITY * rho_liquid,
                KINEMATIC_VISCOSITY * rho_gas,
            ],
            "kinematic_viscosity": KINEMATIC_VISCOSITY,
            "maximum_trajectory_difference": max_errors,
            "maximum_vectorized_divergence": float(np.max(max_divergence[case_index])),
            "maximum_scalar_reference_divergence": max_reference_divergence,
            "maximum_pressure_residual": float(np.max(pressure_residual[case_index])),
            "maximum_step_mass_error": max_mass_error,
            "steps": case_steps,
        })

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "continuum_ns_ch_trajectory_4x4.npz",
        density_pairs=np.asarray(DENSITY_PAIRS, dtype=np.float64),
        phi_initial=phi_initial,
        velocity_initial=velocity_initial,
        phi_vectorized=phi_vectorized,
        phi_scalar_reference=phi_reference,
        velocity_vectorized=velocity_vectorized,
        velocity_scalar_reference=velocity_reference,
        pressure_vectorized=pressure_vectorized,
        pressure_scalar_reference=pressure_reference,
        max_divergence=max_divergence,
        pressure_residual=pressure_residual,
        phase_mass_error=phase_mass_error,
        mixture_mass_error=mixture_mass_error,
    )
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Ten-step periodic continuum NSCH trajectories match the independent scalar direct-DFT/dense-solve oracle",
        "execution": "Classical NumPy vectorized NSCH solver vs independent scalar direct-DFT transforms and dense pressure solve; no quantum circuit, simulator, or QPU",
        "grid": [GRID, GRID],
        "steps": STEPS,
        "dt": DT,
        "gravity": list(GRAVITY),
        "initial_field": "phi=0.15+0.02*cos(2*pi*x/4)*sin(2*pi*y/4), divergence-free periodic velocity of amplitude 0.003",
        "density_ratios": [rho_liquid / rho_gas for rho_liquid, rho_gas in DENSITY_PAIRS],
        "tolerances": TOLERANCES,
        "cases": cases,
        "scope_limitations": [
            "smooth weak-composition fields on a 4x4 periodic grid; no resolved interface",
            "the independent direct-DFT/dense-solve reference is intentionally limited to at most 16 cells",
            "one timestep size, one mobility, one equal-kinematic-viscosity pairing, and one gravity vector",
            "this checks implementation consistency, not physical accuracy, spatial convergence, capillary transients, wetting, or dam-break behavior",
            "no Qiskit circuit, quantum simulator, QPU job, or physical measurement",
        ],
        "raw_arrays": "continuum_ns_ch_trajectory_4x4.npz",
    }
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# 4x4 ten-step continuum NSCH cross-check\n\n"
        "`continuum_ns_ch_trajectory_4x4.npz` preserves all eleven states from four density-ratio trajectories for both the vectorized solver and the independent scalar direct-DFT/dense-pressure reference. The runs include conservative phase diffusion, variable density and viscosity, gravity, capillary stress, and pressure projection. `validation.json` records per-step field errors, pressure residuals, divergence, and mass budgets. This is a smooth-field implementation cross-check on 4x4, not a resolved-interface or physical-flow benchmark.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("two-phase-continuum-trajectory-%Y%m%dT%H%M%SZ")
    output = ROOT / "increment_results" / "two_phase_solver_trajectory" / stamp
    report = run(output)
    print(json.dumps({
        "output": str(output),
        "steps": report["steps"],
        "density_ratios": report["density_ratios"],
        "maximum_trajectory_differences": {
            str(case["density_ratio"]): case["maximum_trajectory_difference"]
            for case in report["cases"]
        },
        "maximum_divergence": max(
            case["maximum_vectorized_divergence"] for case in report["cases"]
        ),
        "maximum_step_mass_error": max(
            case["maximum_step_mass_error"] for case in report["cases"]
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
