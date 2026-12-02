"""Reproducible 4x4 kinetic timestep/reference comparison."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm
import two_phase_lbm_reference as reference


ROOT = Path(__file__).resolve().parent


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    params = lbm.LBMParameters(
        density=1.0,
        kinematic_viscosity=0.05,
        mobility=0.01,
        phase_coupling=1.0,
        bulk_energy=0.02,
        gradient_energy=0.005,
    )
    y, x = np.indices((4, 4), dtype=np.float64)
    angle_x = 2.0 * np.pi * x / 4.0
    angle_y = 2.0 * np.pi * y / 4.0
    phi = 0.2 + 0.02 * np.cos(angle_x) * np.sin(angle_y)
    velocity = np.empty((4, 4, 2), dtype=np.float64)
    velocity[..., 0] = 0.005 * np.sin(angle_x) * np.cos(angle_y)
    velocity[..., 1] = -0.005 * np.cos(angle_x) * np.sin(angle_y)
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
    if diagnostics.max_mach > params.max_mach:
        raise AssertionError("low-Mach domain was exceeded")

    phi_after, pressure_after, velocity_after, _, _ = lbm.macros(actual, params)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "kinetic_step_4x4.npz",
        flow_initial=state.flow,
        phase_initial=state.phase,
        flow_vectorized=actual.flow,
        phase_vectorized=actual.phase,
        flow_scalar_reference=expected.flow,
        phase_scalar_reference=expected.phase,
        phi_after=phi_after,
        pressure_after=pressure_after,
        velocity_after=velocity_after,
    )
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "One periodic equal-density D2Q9 phase-field LBM step cross-checked on 4x4",
        "execution": "Classical NumPy vectorized collision/streaming vs independent scalar-loop collision/pull-stream reference; no quantum circuit, simulator, or QPU",
        "grid": [4, 4],
        "lattice_timestep": 1,
        "parameters": {
            "density": params.density,
            "kinematic_viscosity": params.kinematic_viscosity,
            "mobility": params.mobility,
            "phase_coupling": params.phase_coupling,
            "bulk_energy": params.bulk_energy,
            "gradient_energy": params.gradient_energy,
            "gravity": list(params.gravity),
            "tau_flow": params.tau_flow,
            "tau_phase": params.tau_phase,
        },
        "max_abs_difference_to_scalar_reference": errors,
        "comparison_tolerances": tolerances,
        "diagnostics": diagnostics.__dict__,
        "scope_limitations": [
            "equal-density and equal-viscosity hydrodynamics only",
            "single one-step implementation cross-check on a 4x4 periodic grid",
            "not a resolved interface, static-drop, Laplace-pressure, contact-angle, dam-break, or convergence result",
            "no large-density-ratio mass-flux coupling or wall boundary condition",
            "no quantum state preparation, signed-population readout, circuit streaming, QPU job, or physical measurement",
        ],
        "raw_arrays": "kinetic_step_4x4.npz",
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# 4x4 D2Q9 phase-field LBM cross-check\n\n"
        "`kinetic_step_4x4.npz` preserves the input/output distributions and decoded fields for the vectorized and independent scalar-loop updates. `validation.json` records parameters, relaxation times, numerical errors, and scope limits. This is implementation verification only, not a resolved interface or hardware result.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("two-phase-lbm-4x4-%Y%m%dT%H%M%SZ")
    output = ROOT / "increment_results" / "two_phase_lbm" / stamp
    report = run(output)
    print(json.dumps({
        "output": str(output),
        "max_abs_difference_to_scalar_reference": report["max_abs_difference_to_scalar_reference"],
        "order_parameter_error": (
            report["diagnostics"]["order_parameter_after"]
            - report["diagnostics"]["order_parameter_before"]
        ),
        "max_mach": report["diagnostics"]["max_mach"],
        "max_divergence": report["diagnostics"]["max_divergence"],
    }, indent=2))


if __name__ == "__main__":
    main()
