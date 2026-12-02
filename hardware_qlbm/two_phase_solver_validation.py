"""Reproducible 4x4 one-step comparison for the new periodic NSCH solver."""
from __future__ import annotations

from dataclasses import replace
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
    body_params = replace(params, gravity=(0.03, -0.01))
    body_actual, _ = solver.step(state, body_params)
    body_expected, _ = reference.step(state, body_params)
    rho_before_body = solver.mixture_density(state.phi, body_params)
    rho_after_body = solver.mixture_density(body_actual.phi, body_params)
    momentum_before = np.sum(
        rho_before_body[..., None] * state.velocity, axis=(0, 1)
    ) * body_params.dx**2
    momentum_after = np.sum(
        rho_after_body[..., None] * body_actual.velocity, axis=(0, 1)
    ) * body_params.dx**2
    expected_body_impulse = (
        body_params.dt
        * np.sum(rho_before_body)
        * np.asarray(body_params.gravity, dtype=np.float64)
        * body_params.dx**2
    )
    momentum_balance = {
        "initial_total_momentum": momentum_before.tolist(),
        "final_total_momentum": momentum_after.tolist(),
        "observed_momentum_change": (momentum_after - momentum_before).tolist(),
        "expected_body_force_impulse": expected_body_impulse.tolist(),
        "max_abs_balance_error": float(
            np.max(np.abs(momentum_after - momentum_before - expected_body_impulse))
        ),
        "max_abs_vectorized_vs_direct_reference_velocity": float(
            np.max(np.abs(body_actual.velocity - body_expected.velocity))
        ),
        "gravity": list(body_params.gravity),
    }

    y, x = np.indices((4, 4), dtype=np.float64)
    thermo_phi = 0.2 + 0.08 * np.cos(2.0 * np.pi * x / 4.0) + 0.05 * np.sin(
        2.0 * np.pi * y / 4.0
    )
    thermo_direction = np.cos(2.0 * np.pi * x / 4.0) + 0.3 * np.sin(
        2.0 * np.pi * x / 4.0
    )
    thermo_params = solver.TwoPhaseParameters(
        mobility=0.002,
        bulk_energy=0.03,
        gradient_energy=0.007,
        dx=0.75,
        dt=1e-6,
    )
    capillary_phi = (
        0.25
        + 0.22 * np.sin(2.0 * np.pi * x / 4.0)
        + 0.18 * np.cos(2.0 * np.pi * y / 4.0)
        + 0.1 * np.sin(2.0 * np.pi * (x + y) / 4.0)
    )
    capillary_force = solver.capillary_force(capillary_phi, thermo_params)
    net_capillary_force = np.sum(capillary_force, axis=(0, 1))
    epsilon = 1e-6
    finite_difference = (
        solver.free_energy(thermo_phi + epsilon * thermo_direction, thermo_params)
        - solver.free_energy(thermo_phi - epsilon * thermo_direction, thermo_params)
    ) / (2.0 * epsilon)
    chemical_potential = solver.chemical_potential(thermo_phi, thermo_params)
    variational_derivative = float(
        np.sum(chemical_potential * thermo_direction) * thermo_params.dx**2
    )
    independent_energy = reference.free_energy(thermo_phi, thermo_params)
    ch_rhs = solver.phase_rhs(thermo_phi, np.zeros(thermo_phi.shape + (2,)), thermo_params)
    energy_rate = float(np.sum(chemical_potential * ch_rhs) * thermo_params.dx**2)
    chemical_potential_gradient = solver.gradient(chemical_potential, thermo_params.dx)
    expected_energy_rate = -thermo_params.mobility * float(
        np.sum(chemical_potential_gradient**2) * thermo_params.dx**2
    )
    energy_before_ch = solver.free_energy(thermo_phi, thermo_params)
    energy_after_ch = solver.free_energy(
        thermo_phi + thermo_params.dt * ch_rhs, thermo_params
    )
    thermodynamics = {
        "vectorized_vs_direct_dft_free_energy_abs_error": abs(
            solver.free_energy(thermo_phi, thermo_params) - independent_energy
        ),
        "finite_difference_variational_derivative": finite_difference,
        "chemical_potential_directional_derivative": variational_derivative,
        "variational_derivative_abs_error": abs(finite_difference - variational_derivative),
        "cahn_hilliard_energy_rate": energy_rate,
        "predicted_dissipation_rate": expected_energy_rate,
        "dissipation_identity_abs_error": abs(energy_rate - expected_energy_rate),
        "phase_only_energy_before": energy_before_ch,
        "phase_only_energy_after": energy_after_ch,
        "phase_only_energy_change": energy_after_ch - energy_before_ch,
        "grid": [4, 4],
        "dx": thermo_params.dx,
        "dt": thermo_params.dt,
    }
    capillary_balance = {
        "form": "periodic divergence of kappa*(|grad(phi)|^2 I - grad(phi) outer grad(phi))",
        "max_abs_local_force": float(np.max(np.abs(capillary_force))),
        "net_internal_force": net_capillary_force.tolist(),
        "net_force_max_abs": float(np.max(np.abs(net_capillary_force))),
    }

    errors = {
        "phase_max_abs": float(np.max(np.abs(actual.phi - expected.phi))),
        "velocity_max_abs": float(np.max(np.abs(actual.velocity - expected.velocity))),
        "pressure_max_abs": float(np.max(np.abs(actual.pressure - expected.pressure))),
    }
    tolerances = {"phase_max_abs": 2e-12, "velocity_max_abs": 2e-11, "pressure_max_abs": 2e-9}
    for name, error in errors.items():
        if error > tolerances[name]:
            raise AssertionError(f"{name} error {error:.3e} exceeds {tolerances[name]:.3e}")
    if thermodynamics["vectorized_vs_direct_dft_free_energy_abs_error"] > 1e-13:
        raise AssertionError("free energy disagrees with the direct-DFT reference")
    if thermodynamics["variational_derivative_abs_error"] > 2e-10:
        raise AssertionError("chemical potential failed the finite-difference variation check")
    if thermodynamics["dissipation_identity_abs_error"] > 2e-13:
        raise AssertionError("Cahn-Hilliard free-energy dissipation identity failed")
    if thermodynamics["phase_only_energy_change"] >= 0.0:
        raise AssertionError("small phase-only Cahn-Hilliard step did not lower free energy")
    if capillary_balance["max_abs_local_force"] <= 1e-8:
        raise AssertionError("periodic capillary-force check did not exercise a nonuniform force")
    if capillary_balance["net_force_max_abs"] > 2e-15:
        raise AssertionError("periodic capillary stress did not conserve total momentum")
    if momentum_balance["max_abs_balance_error"] > 2e-14:
        raise AssertionError("total mixture momentum disagrees with the body-force impulse")
    if momentum_balance["max_abs_vectorized_vs_direct_reference_velocity"] > 2e-11:
        raise AssertionError("gravity-driven step disagrees with the independent reference")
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
        thermodynamic_phi=thermo_phi,
        thermodynamic_chemical_potential=chemical_potential,
        thermodynamic_phase_rhs=ch_rhs,
        capillary_phi=capillary_phi,
        capillary_force=capillary_force,
        velocity_with_gravity=body_actual.velocity,
        velocity_with_gravity_reference=body_expected.velocity,
    )
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "One complete periodic NSCH timestep cross-checked and discrete free-energy identities verified on 4x4",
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
        "thermodynamic_checks": thermodynamics,
        "capillary_balance": capillary_balance,
        "momentum_balance": momentum_balance,
        "scope_limitations": [
            "single one-step implementation cross-check on a 4x4 periodic grid",
            "free-energy variation and Cahn-Hilliard dissipation identities checked on smooth 4x4 fields only",
            "periodic capillary stress conservation checked on a nonuniform 4x4 field; interface force balance is not established",
            "periodic global momentum budget checked with uniform gravity on the same small domain",
            "not a resolved interface, static-drop, Laplace-pressure, wetting, dam-break, or grid-convergence result",
            "not a kinetic LBM population update or end-to-end quantum/hybrid circuit",
            "no QPU job or physical hardware measurement",
        ],
        "raw_arrays": "step_4x4.npz",
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# 4x4 NSCH timestep and thermodynamic checks\n\n"
        "`step_4x4.npz` preserves the input and outputs from the vectorized NumPy step, the independent direct-DFT/dense-solve oracle, the smooth field used for free-energy checks, the nonuniform capillary-force field, and a gravity-driven step. `validation.json` records numerical differences, solver residuals, the free-energy variation and dissipation checks, the net periodic Korteweg force, and the integrated momentum budget. These checks do not resolve an interface, establish Laplace pressure, or constitute a QPU result.\n",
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
        "thermodynamic_checks": report["thermodynamic_checks"],
        "capillary_balance": report["capillary_balance"],
        "momentum_balance": report["momentum_balance"],
    }, indent=2))


if __name__ == "__main__":
    main()
