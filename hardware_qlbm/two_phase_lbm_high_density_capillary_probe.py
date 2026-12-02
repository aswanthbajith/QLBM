"""Record high-density capillary-response failures in the current SRT D2Q9 model.

This is a diagnostic probe, not a passing validation. It varies free-energy
scale and kinematic viscosity at fixed nominal density ratio and reports the
first rejected timestep without clipping the phase field.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm


ROOT = Path(__file__).resolve().parent
GRID = 64
RADIUS = 12.0
ELLIPTICITY = 0.04
AMPLITUDE = 0.9999
BULK_ENERGY = 0.01
GRADIENT_ENERGY = 0.0325
RHO_LIQUID = 1.0
RHO_GAS = 1.2 / 1000.0
MOBILITY = 1e-6
STEPS = 100
CASES = (
    {"label": "sigma_0p1_nu_0p1", "free_energy_scale": 0.1, "kinematic_viscosity": 0.1},
    {"label": "sigma_0p03_nu_0p1", "free_energy_scale": 0.03, "kinematic_viscosity": 0.1},
    {"label": "sigma_0p1_nu_0p3", "free_energy_scale": 0.1, "kinematic_viscosity": 0.3},
    {"label": "sigma_0p03_nu_0p3", "free_energy_scale": 0.03, "kinematic_viscosity": 0.3},
)


def _initial_phase(bulk_energy: float, gradient_energy: float) -> np.ndarray:
    y, x = np.indices((GRID, GRID), dtype=np.float64)
    dx = (x - GRID / 2.0 + GRID / 2.0) % GRID - GRID / 2.0
    dy = (y - GRID / 2.0 + GRID / 2.0) % GRID - GRID / 2.0
    radial = np.sqrt(
        (dx / (1.0 + ELLIPTICITY)) ** 2
        + (dy / (1.0 - ELLIPTICITY)) ** 2
    )
    width = np.sqrt(2.0 * gradient_energy / bulk_energy)
    return AMPLITUDE * np.tanh((RADIUS - radial) / width)


def _parameters(case: dict[str, float | str]) -> lbm.LBMParameters:
    scale = float(case["free_energy_scale"])
    viscosity = float(case["kinematic_viscosity"])
    return lbm.LBMParameters(
        rho_liquid=RHO_LIQUID,
        rho_gas=RHO_GAS,
        dynamic_viscosity_liquid=viscosity * RHO_LIQUID,
        dynamic_viscosity_gas=viscosity * RHO_GAS,
        mobility=MOBILITY,
        phase_coupling=10.0 * MOBILITY,
        bulk_energy=BULK_ENERGY * scale,
        gradient_energy=GRADIENT_ENERGY * scale,
        max_mach=0.2,
    )


def _run_case(case: dict[str, float | str], phi_initial: np.ndarray):
    params = _parameters(case)
    velocity_initial = np.zeros(phi_initial.shape + (2,), dtype=np.float64)
    state = lbm.initialize(phi_initial, velocity_initial, pressure=0.0, params=params)
    density_initial = params.density(phi_initial)
    maximum_speed = 0.0
    maximum_mach = 0.0
    maximum_divergence = 0.0
    maximum_momentum_residual = 0.0
    failure: dict[str, object] | None = None

    for attempt in range(1, STEPS + 1):
        try:
            state, diagnostics = lbm.step(state, params)
        except (ValueError, ArithmeticError) as exc:
            failure = {
                "attempted_step": attempt,
                "last_completed_step": state.step,
                "exception_type": type(exc).__name__,
                "message": str(exc),
            }
            break
        maximum_speed = max(maximum_speed, diagnostics.max_speed)
        maximum_mach = max(maximum_mach, float(diagnostics.max_mach))
        maximum_divergence = max(maximum_divergence, diagnostics.max_divergence)
        maximum_momentum_residual = max(
            maximum_momentum_residual,
            float(np.max(np.abs(diagnostics.momentum_balance_residual))),
        )

    phi_final, pressure_final, velocity_final, _, _ = lbm.macros(state, params)
    density_final = params.density(phi_final)
    metrics: dict[str, object] = {
        "label": case["label"],
        "nominal_density_ratio": RHO_LIQUID / RHO_GAS,
        "initial_effective_density_ratio": float(
            np.max(density_initial) / np.min(density_initial)
        ),
        "final_effective_density_ratio_at_last_completed_step": float(
            np.max(density_final) / np.min(density_final)
        ),
        "density_liquid_gas": [RHO_LIQUID, RHO_GAS],
        "dynamic_viscosity_liquid_gas": [
            params.dynamic_viscosity_liquid,
            params.dynamic_viscosity_gas,
        ],
        "kinematic_viscosity": float(case["kinematic_viscosity"]),
        "tau_flow": float(params.tau_flow(np.asarray([1.0]))[0]),
        "tau_phase": params.tau_phase,
        "free_energy_scale": float(case["free_energy_scale"]),
        "bulk_energy": params.bulk_energy,
        "gradient_energy": params.gradient_energy,
        "grid": [GRID, GRID],
        "steps_requested": STEPS,
        "steps_completed": state.step,
        "failure": failure,
        "last_completed_phase_range": [
            float(np.min(phi_final)),
            float(np.max(phi_final)),
        ],
        "phase_mass_error_at_last_completed_step": float(
            np.sum(phi_final - phi_initial)
        ),
        "maximum_speed_before_failure": maximum_speed,
        "maximum_mach_before_failure": maximum_mach,
        "maximum_divergence_before_failure": maximum_divergence,
        "maximum_step_momentum_residual_before_failure": maximum_momentum_residual,
        "gates": {
            "completed_full_horizon": state.step == STEPS,
            "phase_bounded_at_last_completed_step": bool(
                np.min(phi_final) >= -1.0 and np.max(phi_final) <= 1.0
            ),
        },
    }
    arrays = {
        f"phase_last_completed_{case['label']}": phi_final,
        f"pressure_last_completed_{case['label']}": pressure_final,
        f"velocity_last_completed_{case['label']}": velocity_final,
        f"density_last_completed_{case['label']}": density_final,
    }
    return metrics, arrays


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    reference_params = _parameters(CASES[0])
    phi_initial = _initial_phase(
        reference_params.bulk_energy, reference_params.gradient_energy
    )
    all_metrics: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {"phase_initial": phi_initial}
    for case in CASES:
        metrics, case_arrays = _run_case(case, phi_initial)
        all_metrics.append(metrics)
        arrays.update(case_arrays)

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "exploratory high-density capillary probe; the current SRT D2Q9 implementation did not complete the tested capillary horizon",
        "execution": "classical NumPy SRT D2Q9; no quantum circuit, simulator, or QPU",
        "phase_model": "unmodified convective Cahn-Hilliard BGK update; no profile correction, flux correction, MRT collision, filtering, or clipping",
        "initial_condition": "64x64 periodic weak ellipse released from zero velocity and zero pressure",
        "phase_amplitude": AMPLITUDE,
        "ellipse_radius": RADIUS,
        "ellipticity_parameter": ELLIPTICITY,
        "mobility": MOBILITY,
        "phase_coupling": 10.0 * MOBILITY,
        "cases": all_metrics,
        "scope_limitations": [
            "this is a failure probe, not a passing dynamic-flow validation",
            "one grid, one ellipse, one nominal density pair, and a 100-step requested horizon",
            "free-energy and kinematic-viscosity scales vary; their dimensionless capillary and inertial times are not held fixed across all cases",
            "a rejected step is not clipped or replaced; saved final fields are from the last completed step",
            "does not assess the published MRT/profile-corrected/filtering method, continuum NSCH solver, wetting, dam-break behavior, or QPU execution",
        ],
        "raw_arrays": "high_density_capillary_last_completed_fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "high_density_capillary_last_completed_fields.npz",
        **arrays,
    )
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# Exploratory high-density D2Q9 capillary probe\n\n"
        "This diagnostic records four parameter variants for an unmodified SRT "
        "D2Q9 solver. The 64x64, nominal 833:1 ellipse was initialized at rest "
        "with zero pressure; the run stops and records the last completed state "
        "when the solver rejects a phase field outside its bounds. No values are "
        "clipped. The report is explicitly a failure probe, not a passing "
        "high-density capillary-flow result. Density ratio alone does not fix the "
        "dimensionless capillary/inertial time scales across the four variants.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-lbm-capillary-probe-%Y%m%dT%H%M%SZ"
    )
    output = (
        ROOT
        / "increment_results"
        / "two_phase_lbm_high_density_capillary_probe"
        / stamp
    )
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "cases": [
                    {
                        "label": case["label"],
                        "steps_completed": case["steps_completed"],
                        "failure": case["failure"],
                        "maximum_mach": case["maximum_mach_before_failure"],
                        "phase_range": case["last_completed_phase_range"],
                    }
                    for case in report["cases"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
