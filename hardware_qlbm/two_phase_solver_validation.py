"""Reproducible 4x4 one-step comparison for the new periodic NSCH solver."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_reference as reference
import two_phase_solver as solver


ROOT = Path(__file__).resolve().parent


def case() -> tuple[solver.TwoPhaseState, solver.TwoPhaseParameters]:
    y, x = np.indices((4, 4), dtype=np.float64)
    angle_x = 2.0 * np.pi * x / 4.0
    angle_y = 2.0 * np.pi * y / 4.0
    phi = 0.2 + 0.02 * np.cos(angle_x) * np.sin(angle_y)
    velocity = np.empty((4, 4, 2), dtype=np.float64)
    velocity[..., 0] = 0.01 * np.sin(angle_x) * np.cos(angle_y)
    velocity[..., 1] = -0.01 * np.cos(angle_x) * np.sin(angle_y)
    state = solver.TwoPhaseState(phi, velocity, np.zeros((4, 4), dtype=np.float64))
    params = solver.TwoPhaseParameters(
        rho_liquid=10.0,
        rho_gas=1.0,
        viscosity_liquid=0.05,
        viscosity_gas=0.07,
        mobility=0.001,
        bulk_energy=0.02,
        gradient_energy=0.005,
        dt=1e-5,
    )
    return state, params


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    state, params = case()
    actual, actual_diagnostics = solver.step(state, params)
    expected, expected_diagnostics = reference.step(state, params)

    errors = {
        "phase_max_abs": float(np.max(np.abs(actual.phi - expected.phi))),
        "velocity_max_abs": float(np.max(np.abs(actual.velocity - expected.velocity))),
        "pressure_max_abs": float(np.max(np.abs(actual.pressure - expected.pressure))),
    }
    tolerances = {"phase_max_abs": 2e-12, "velocity_max_abs": 2e-11, "pressure_max_abs": 2e-9}
    for name, error in errors.items():
        if error > tolerances[name]:
            raise AssertionError(f"{name} error {error:.3e} exceeds {tolerances[name]:.3e}")
    if actual_diagnostics.max_divergence > 1e-9:
        raise AssertionError("pressure projection did not produce a divergence-free velocity")
    if abs(actual_diagnostics.phase_mass_after - actual_diagnostics.phase_mass_before) > 1e-10:
        raise AssertionError("phase mass was not conserved")
    if abs(actual_diagnostics.mixture_mass_after - actual_diagnostics.mixture_mass_before) > 1e-9:
        raise AssertionError("mixture mass was not conserved")

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "step_4x4.npz",
        phi_initial=state.phi,
        velocity_initial=state.velocity,
        phi_vectorized=actual.phi,
        velocity_vectorized=actual.velocity,
        pressure_vectorized=actual.pressure,
        phi_scalar_reference=expected.phi,
        velocity_scalar_reference=expected.velocity,
        pressure_scalar_reference=expected.pressure,
    )
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "One complete periodic NSCH timestep cross-checked on 4x4",
        "execution": "Classical NumPy vectorized solver vs direct scalar DFT and dense pressure solve; no quantum circuit, simulator, or QPU",
        "grid": [4, 4],
        "timestep": params.dt,
        "reference_densities_liquid_gas": [params.rho_liquid, params.rho_gas],
        "relative_density_ratio": params.rho_liquid / params.rho_gas,
        "parameters": {
            "viscosities_liquid_gas": [params.viscosity_liquid, params.viscosity_gas],
            "mobility": params.mobility,
            "bulk_energy": params.bulk_energy,
            "gradient_energy": params.gradient_energy,
            "dx": params.dx,
            "gravity": list(params.gravity),
        },
        "max_abs_difference_to_scalar_reference": errors,
        "comparison_tolerances": tolerances,
        "vectorized_diagnostics": actual_diagnostics.__dict__,
        "scalar_reference_diagnostics": expected_diagnostics.__dict__,
        "scope_limitations": [
            "single one-step implementation cross-check on a 4x4 periodic grid",
            "not a resolved interface, static-drop, Laplace-pressure, wetting, dam-break, or grid-convergence result",
            "not a kinetic LBM population update or end-to-end quantum/hybrid circuit",
            "no QPU job or physical hardware measurement",
        ],
        "raw_arrays": "step_4x4.npz",
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# 4x4 NSCH timestep cross-check\n\n"
        "`step_4x4.npz` preserves the input and outputs from the vectorized NumPy step and the independent direct-DFT/dense-solve oracle. `validation.json` records model parameters, numerical differences, solver residuals, and scope limits. This is implementation verification only; it is not a resolved two-phase interface benchmark or QPU result.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("two-phase-solver-4x4-%Y%m%dT%H%M%SZ")
    report = run(ROOT / "increment_results" / "two_phase_solver" / stamp)
    print(json.dumps({
        "output": str(ROOT / "increment_results" / "two_phase_solver" / stamp),
        "max_abs_difference_to_scalar_reference": report["max_abs_difference_to_scalar_reference"],
        "vectorized_max_divergence": report["vectorized_diagnostics"]["max_divergence"],
        "phase_mass_error": (
            report["vectorized_diagnostics"]["phase_mass_after"]
            - report["vectorized_diagnostics"]["phase_mass_before"]
        ),
        "mixture_mass_error": (
            report["vectorized_diagnostics"]["mixture_mass_after"]
            - report["vectorized_diagnostics"]["mixture_mass_before"]
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
