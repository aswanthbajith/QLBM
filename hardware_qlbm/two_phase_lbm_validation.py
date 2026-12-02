"""Reproducible 4x4 variable-density kinetic timestep/reference comparison."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm
import two_phase_lbm_reference as reference


ROOT = Path(__file__).resolve().parent
DENSITY_PAIRS = ((1.0, 1.0), (10.0, 1.0), (100.0, 1.0), (1000.0, 1.2))


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    y, x = np.indices((4, 4), dtype=np.float64)
    angle_x = 2.0 * np.pi * x / 4.0
    angle_y = 2.0 * np.pi * y / 4.0
    phi = 0.2 + 0.02 * np.cos(angle_x) * np.sin(angle_y)
    velocity = np.empty((4, 4, 2), dtype=np.float64)
    velocity[..., 0] = 0.005 * np.sin(angle_x) * np.cos(angle_y)
    velocity[..., 1] = -0.005 * np.cos(angle_x) * np.sin(angle_y)

    inputs_flow = []
    inputs_phase = []
    outputs_flow = []
    outputs_phase = []
    references_flow = []
    references_phase = []
    decoded_phi = []
    decoded_pressure = []
    decoded_velocity = []
    cases = []
    max_phase_error = 0.0
    max_flow_error = 0.0

    for rho_liquid, rho_gas in DENSITY_PAIRS:
        params = lbm.LBMParameters(
            rho_liquid=rho_liquid,
            rho_gas=rho_gas,
            dynamic_viscosity_liquid=0.05,
            dynamic_viscosity_gas=0.07,
            mobility=0.01,
            phase_coupling=1.0,
            bulk_energy=0.02,
            gradient_energy=0.005,
        )
        state = lbm.initialize(phi, velocity, params=params)
        actual, diagnostics = lbm.step(state, params)
        expected, _ = reference.step(state, params)
        errors = {
            "phase_populations_max_abs": float(np.max(np.abs(actual.phase - expected.phase))),
            "flow_populations_max_abs": float(np.max(np.abs(actual.flow - expected.flow))),
        }
        tolerances = {"phase_populations_max_abs": 2e-13, "flow_populations_max_abs": 2e-13}
        for name, error in errors.items():
            if error > tolerances[name]:
                raise AssertionError(f"{name} error {error:.3e} exceeds {tolerances[name]:.3e}")
        if abs(diagnostics.order_parameter_after - diagnostics.order_parameter_before) > 1e-10:
            raise AssertionError("periodic order parameter was not conserved")
        if abs(diagnostics.mixture_mass_after - diagnostics.mixture_mass_before) > 1e-9 * max(
            1.0, diagnostics.mixture_mass_before
        ):
            raise AssertionError("periodic mixture mass was not conserved")
        if diagnostics.max_mach > params.max_mach:
            raise AssertionError("low-Mach domain was exceeded")

        phi_after, pressure_after, velocity_after, _, _ = lbm.macros(actual, params)
        inputs_flow.append(state.flow)
        inputs_phase.append(state.phase)
        outputs_flow.append(actual.flow)
        outputs_phase.append(actual.phase)
        references_flow.append(expected.flow)
        references_phase.append(expected.phase)
        decoded_phi.append(phi_after)
        decoded_pressure.append(pressure_after)
        decoded_velocity.append(velocity_after)
        max_phase_error = max(max_phase_error, errors["phase_populations_max_abs"])
        max_flow_error = max(max_flow_error, errors["flow_populations_max_abs"])
        cases.append({
            "reference_densities_liquid_gas": [rho_liquid, rho_gas],
            "density_ratio": rho_liquid / rho_gas,
            "dynamic_viscosities_liquid_gas": [
                params.dynamic_viscosity_liquid,
                params.dynamic_viscosity_gas,
            ],
            "kinematic_viscosity_range": [
                float(np.min(params.kinematic_viscosity(phi))),
                float(np.max(params.kinematic_viscosity(phi))),
            ],
            "tau_flow_range": [
                float(np.min(params.tau_flow(phi))),
                float(np.max(params.tau_flow(phi))),
            ],
            "tau_phase": params.tau_phase,
            "max_abs_difference_to_scalar_reference": errors,
            "diagnostics": diagnostics.__dict__,
        })

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "kinetic_step_4x4.npz",
        density_pairs=np.asarray(DENSITY_PAIRS, dtype=np.float64),
        flow_initial=np.stack(inputs_flow),
        phase_initial=np.stack(inputs_phase),
        flow_vectorized=np.stack(outputs_flow),
        phase_vectorized=np.stack(outputs_phase),
        flow_scalar_reference=np.stack(references_flow),
        phase_scalar_reference=np.stack(references_phase),
        phi_after=np.stack(decoded_phi),
        pressure_after=np.stack(decoded_pressure),
        velocity_after=np.stack(decoded_velocity),
    )
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Four variable-density periodic D2Q9 phase-field LBM steps cross-checked on 4x4",
        "execution": "Classical NumPy vectorized collision/streaming vs independent scalar-loop collision/pull-stream reference; no quantum circuit, simulator, or QPU",
        "grid": [4, 4],
        "lattice_timestep": 1,
        "initial_field": "phi=0.2+0.02*cos(2*pi*x/4)*sin(2*pi*y/4), low-Mach periodic velocity field",
        "density_ratios": [rho_liquid / rho_gas for rho_liquid, rho_gas in DENSITY_PAIRS],
        "cases": cases,
        "maximum_across_cases_abs_difference": {
            "phase_populations": max_phase_error,
            "flow_populations": max_flow_error,
        },
        "comparison_tolerances": {
            "phase_populations_max_abs": 2e-13,
            "flow_populations_max_abs": 2e-13,
        },
        "scope_limitations": [
            "one step per case on a 4x4 periodic grid with a smooth weak-composition field",
            "not a resolved interface, static-drop, Laplace-pressure, contact-angle, dam-break, or convergence result",
            "BGK low-Mach scheme; no claim of large-density-ratio stability for developed interfaces",
            "no wall boundary condition, quantum state preparation, signed-population readout, circuit streaming, QPU job, or physical measurement",
        ],
        "raw_arrays": "kinetic_step_4x4.npz",
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# 4x4 variable-density D2Q9 phase-field LBM cross-check\n\n"
        "`kinetic_step_4x4.npz` preserves four reference-density cases, their input/output distributions, and decoded fields for the vectorized and independent scalar-loop updates. `validation.json` records per-case parameters, relaxation times, numerical errors, and scope limits. These are implementation checks on a smooth weak-composition field, not resolved-interface or hardware results.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("two-phase-lbm-4x4-%Y%m%dT%H%M%SZ")
    output = ROOT / "increment_results" / "two_phase_lbm" / stamp
    report = run(output)
    print(json.dumps({
        "output": str(output),
        "maximum_across_cases_abs_difference": report["maximum_across_cases_abs_difference"],
        "density_ratios": report["density_ratios"],
    }, indent=2))


if __name__ == "__main__":
    main()
