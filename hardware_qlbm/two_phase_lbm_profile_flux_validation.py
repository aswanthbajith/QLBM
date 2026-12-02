"""Compare strict SRT with the exploratory local profile/flux correction."""
from __future__ import annotations

from dataclasses import replace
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
STEPS = 100


def _parameters() -> lbm.LBMParameters:
    viscosity = 0.1
    rho_liquid = 1.0
    rho_gas = 1.2 / 1000.0
    mobility = 1e-6
    return lbm.LBMParameters(
        rho_liquid=rho_liquid,
        rho_gas=rho_gas,
        dynamic_viscosity_liquid=viscosity * rho_liquid,
        dynamic_viscosity_gas=viscosity * rho_gas,
        mobility=mobility,
        phase_coupling=10.0 * mobility,
        bulk_energy=0.001,
        gradient_energy=0.00325,
        max_mach=0.2,
    )


def _initial_phase(params: lbm.LBMParameters) -> np.ndarray:
    y, x = np.indices((GRID, GRID), dtype=np.float64)
    dx = (x - GRID / 2.0 + GRID / 2.0) % GRID - GRID / 2.0
    dy = (y - GRID / 2.0 + GRID / 2.0) % GRID - GRID / 2.0
    radial = np.sqrt(
        (dx / (1.0 + ELLIPTICITY)) ** 2
        + (dy / (1.0 - ELLIPTICITY)) ** 2
    )
    width = np.sqrt(2.0 * params.gradient_energy / params.bulk_energy)
    return AMPLITUDE * np.tanh((RADIUS - radial) / width)


def _run_case(
    label: str,
    params: lbm.LBMParameters,
    phi_initial: np.ndarray,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    state = lbm.initialize(
        phi_initial, np.zeros(phi_initial.shape + (2,), dtype=np.float64), params=params
    )
    maximum_speed = 0.0
    maximum_mach = 0.0
    maximum_momentum_residual = 0.0
    maximum_profile_change = 0.0
    failure: dict[str, object] | None = None
    for attempt in range(1, STEPS + 1):
        try:
            state, diagnostics = lbm.step(state, params)
        except (ValueError, ArithmeticError) as error:
            failure = {
                "attempted_step": attempt,
                "last_completed_step": state.step,
                "exception_type": type(error).__name__,
                "message": str(error),
            }
            break
        maximum_speed = max(maximum_speed, diagnostics.max_speed)
        maximum_mach = max(maximum_mach, diagnostics.max_mach)
        maximum_momentum_residual = max(
            maximum_momentum_residual,
            float(np.max(np.abs(diagnostics.momentum_balance_residual))),
        )
        maximum_profile_change = max(
            maximum_profile_change,
            diagnostics.profile_flux_correction_max_abs_change,
        )

    phi, pressure, velocity, _mu, _force = lbm.macros(state, params)
    density = params.density(phi)
    report: dict[str, object] = {
        "label": label,
        "requested_steps": STEPS,
        "completed_steps": state.step,
        "failure": failure,
        "grid": [GRID, GRID],
        "nominal_density_ratio": params.rho_liquid / params.rho_gas,
        "initial_effective_density_ratio": float(
            np.max(params.density(phi_initial)) / np.min(params.density(phi_initial))
        ),
        "last_completed_phase_range": [float(np.min(phi)), float(np.max(phi))],
        "phase_mass_error": float(np.sum(phi - phi_initial)),
        "maximum_speed": maximum_speed,
        "maximum_mach": maximum_mach,
        "maximum_step_momentum_residual": maximum_momentum_residual,
        "maximum_local_profile_flux_change": maximum_profile_change,
        "profile_correction_width": params.profile_correction_width,
        "completed_horizon": state.step == STEPS,
    }
    arrays = {
        f"phase_{label}": phi,
        f"flow_{label}": state.flow,
        f"pressure_{label}": pressure,
        f"velocity_{label}": velocity,
        f"density_{label}": density,
    }
    return report, arrays


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    base = _parameters()
    phi_initial = _initial_phase(base)
    width = 2.0 * np.sqrt(2.0 * base.gradient_energy / base.bulk_energy)
    cases = (
        ("strict_srt", base),
        (
            "local_profile_flux",
            replace(base, profile_correction_width=float(width)),
        ),
    )
    reports: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {"phase_initial": phi_initial}
    for label, params in cases:
        case_report, case_arrays = _run_case(label, params, phi_initial)
        reports.append(case_report)
        arrays.update(case_arrays)

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "exploratory local profile/flux correction did not extend the strict SRT high-density capillary horizon",
        "execution": "classical NumPy D2Q9; no quantum simulator or QPU",
        "model": "SRT D2Q9 Cahn-Hilliard phase update plus optional profile-restoring and bulk-diffusion-removal flux correction; correction uses local conservative face-flux limiting and corresponding diffusive momentum transfer",
        "initial_condition": "64x64 periodic weak ellipse released from zero velocity and zero pressure",
        "phase_amplitude": AMPLITUDE,
        "interface_width": width,
        "steps_requested": STEPS,
        "cases": reports,
        "interpretation_limits": [
            "this is a stability comparison, not a validated capillary-flow benchmark",
            "the local profile/flux correction is an exploratory modification of the baseline kinetic model",
            "no clipping or global phase projection is used",
            "the local correction cannot repair a streamed BGK phase field that has already left [-1,1]",
            "one grid, one ellipse, one density pair, and one parameter set were tested",
            "no independent hydrodynamic transient oracle, convergence study, wetting model, dam-break model, or QPU execution is included",
        ],
        "raw_arrays": "profile_flux_comparison_fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "profile_flux_comparison_fields.npz", **arrays)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# Exploratory local profile/flux correction comparison\n\n"
        "This artifact compares strict SRT D2Q9 against an opt-in local conservative "
        "profile/flux correction on one 64x64, nominal 833.33:1 ellipse released "
        "from rest. The correction did not extend the baseline phase-bound horizon. "
        "It is retained as a failed stability experiment, not a validated fix. "
        "See `validation.json` for settings and exceptions.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-lbm-profile-flux-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_lbm_profile_flux" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "cases": [
                    {
                        "label": case["label"],
                        "completed_steps": case["completed_steps"],
                        "failure": case["failure"],
                    }
                    for case in report["cases"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
