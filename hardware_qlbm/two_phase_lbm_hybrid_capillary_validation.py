"""Run the complete 64x64 D2Q9 hybrid timestep against its classical path.

The experiment advances a weak ellipse and a pressure-balanced circle for
200 steps at the already demonstrated effective density contrast. The
``logical_exact`` mode uses NumPy amplitudes and exact logical streaming; it
does not submit a circuit to hardware or use finite-shot measurements.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm
import two_phase_lbm_high_density_capillary_validation as capillary_study
import two_phase_solver_runner as runner


ROOT = Path(__file__).resolve().parent
AMPLITUDE = capillary_study.SUCCESSFUL_AMPLITUDE
STEPS = capillary_study.STEPS


def _case_metrics(
    label: str,
    result: runner.SolverRun,
    phi_initial: np.ndarray,
    pressure_initial: np.ndarray | float,
    params: lbm.LBMParameters,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    phi, pressure, velocity, _mu, _force = lbm.macros(result.state, params)
    initial_density = params.density(phi_initial)
    final_density = params.density(phi)
    initial_state = lbm.initialize(
        phi_initial,
        np.zeros(phi_initial.shape + (2,), dtype=np.float64),
        pressure=pressure_initial,
        params=params,
    )
    initial_momentum = np.sum(
        initial_density[..., None] * lbm.macros(initial_state, params)[2], axis=(0, 1)
    )
    final_momentum = np.sum(final_density[..., None] * velocity, axis=(0, 1))
    relative_momentum_error = float(
        np.max(np.abs(final_momentum - initial_momentum))
    ) / max(1.0, float(np.max(np.abs(initial_momentum))))
    maximum_mach = max((item.max_mach for item in result.diagnostics), default=0.0)
    maximum_speed = max((item.max_speed for item in result.diagnostics), default=0.0)
    aspect_initial = capillary_study._aspect_ratio(phi_initial, AMPLITUDE)
    aspect_final = capillary_study._aspect_ratio(phi, AMPLITUDE)
    energy_initial = capillary_study._free_energy(phi_initial, params)
    energy_final = capillary_study._free_energy(phi, params)
    metrics: dict[str, object] = {
        "label": label,
        "steps_requested": STEPS,
        "steps_completed": result.state.step,
        "initial_effective_density_ratio": float(
            np.max(initial_density) / np.min(initial_density)
        ),
        "phase_mass_error": float(np.sum(phi) - np.sum(phi_initial)),
        "initial_aspect_ratio": aspect_initial,
        "final_aspect_ratio": aspect_final,
        "initial_free_energy": energy_initial,
        "final_free_energy": energy_final,
        "free_energy_change": energy_final - energy_initial,
        "relative_global_momentum_error": relative_momentum_error,
        "maximum_mach": maximum_mach,
        "maximum_speed": maximum_speed,
        "final_phase_range": [float(np.min(phi)), float(np.max(phi))],
        "gates": {
            "completed_200_steps": result.state.step == STEPS,
            "phase_bounded": bool(np.min(phi) >= -1.0 and np.max(phi) <= 1.0),
            "phase_mass_error_below_1e-8": bool(
                abs(float(np.sum(phi) - np.sum(phi_initial))) <= 1e-8
            ),
            "maximum_mach_below_0p05": bool(maximum_mach <= 0.05),
            "global_momentum_error_below_1e-8": bool(
                relative_momentum_error <= 1e-8
            ),
        },
    }
    if label == "ellipse":
        metrics["gates"]["aspect_ratio_decreased"] = aspect_final < aspect_initial - 1e-4
        metrics["gates"]["free_energy_decreased"] = energy_final < energy_initial
    else:
        metrics["gates"]["circle_round_within_0p005"] = abs(aspect_final - 1.0) <= 0.005
        metrics["gates"]["maximum_speed_below_2e-4"] = maximum_speed <= 2e-4
    fields = {
        f"{label}_phase_final": phi,
        f"{label}_pressure_final": pressure,
        f"{label}_velocity_final": velocity,
        f"{label}_density_final": final_density,
    }
    return metrics, fields


def run(output: Path) -> dict[str, object]:
    """Advance and compare both execution paths, refusing output overwrite."""
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    params = capillary_study._parameters()
    ellipse = capillary_study._profile(
        params, amplitude=AMPLITUDE, ellipticity=capillary_study.ELLIPTICITY
    )
    circle = capillary_study._profile(params, amplitude=AMPLITUDE, ellipticity=0.0)
    balanced_circle_pressure, pressure_diagnostics = lbm.capillary_pressure_balance(
        circle, params
    )
    cases: dict[str, object] = {}
    arrays: dict[str, np.ndarray] = {
        "ellipse_phase_initial": ellipse,
        "circle_control_phase_initial": circle,
        "circle_balanced_pressure_initial": balanced_circle_pressure,
    }

    for label, phase, initial_pressure in (
        ("ellipse", ellipse, 0.0),
        ("circle_control", circle, balanced_circle_pressure),
    ):
        initial = lbm.initialize(
            phase,
            np.zeros(phase.shape + (2,), dtype=np.float64),
            pressure=initial_pressure,
            params=params,
        )
        classical = runner.run_solver(
            initial, params, steps=STEPS, mode="classical"
        )
        logical = runner.run_solver(
            initial, params, steps=STEPS, mode="logical_exact"
        )
        classical_metrics, classical_fields = _case_metrics(
            label, classical, phase, initial_pressure, params
        )
        logical_metrics, logical_fields = _case_metrics(
            label, logical, phase, initial_pressure, params
        )
        errors = runner.compare_states(logical.state, classical.state, params)
        equality_gate = max(errors.values()) <= 2e-12
        classical_metrics["gates"]["classical_vs_logical_exact_below_2e-12"] = equality_gate
        logical_metrics["gates"]["classical_vs_logical_exact_below_2e-12"] = equality_gate
        cases[label] = {
            "classical": classical_metrics,
            "logical_exact": logical_metrics,
            "classical_vs_logical_max_abs_errors": errors,
            "logical_resource_report": {
                "execution": logical.report["execution"],
                "resources": logical.report["resources"],
                "model_parameters": logical.report["model_parameters"],
                "steps_requested": logical.report["steps_requested"],
                "steps_completed": logical.report["steps_completed"],
            },
        }
        arrays.update(
            {
                f"{label}_classical_{name.removeprefix(f'{label}_')}": value
                for name, value in classical_fields.items()
            }
        )
        arrays.update(
            {
                f"{label}_logical_exact_{name.removeprefix(f'{label}_')}": value
                for name, value in logical_fields.items()
            }
        )

    all_gates = {
        f"{label}_{mode}_{gate}": passed
        for label, case in cases.items()
        for mode in ("classical", "logical_exact")
        for gate, passed in case[mode]["gates"].items()
    }
    all_gates["all_gates_pass"] = all(all_gates.values())
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete periodic D2Q9 hybrid timestep comparison within the tested effective-160.6:1 capillary regime",
        "model": "two-distribution D2Q9 Cahn-Hilliard phase-field LBM with SRT collision, variable density/viscosity force corrections, and periodic streaming",
        "execution_boundary": "logical_exact uses classical collision/forces, direct known-state NumPy amplitude loading, exact NumPy logical streaming and probability decode; no Qiskit circuit, finite-shot sample, backend, noise model, or QPU is used",
        "parameters": asdict(params),
        "grid": [capillary_study.GRID, capillary_study.GRID],
        "phase_amplitude": AMPLITUDE,
        "nominal_material_density_ratio": params.rho_liquid / params.rho_gas,
        "pressure_balanced_circle_diagnostics": asdict(pressure_diagnostics),
        "cases": cases,
        "gates": all_gates,
        "limitations": [
            "the effective initial density ratio is about 160.6:1 even though the material pair is nominally 833.33:1",
            "one grid, one interface width and one 200-step horizon are tested",
            "the circle control is pressure-balanced and does not establish a general dynamic transient reference",
            "the scalar reference is an independent implementation of the same discrete equations, not an independent continuum solution",
            "Qiskit finite-shot and physical hardware execution are not part of this exact-logical experiment",
            "the near-pure effective-800:1 capillary case remains unvalidated and has separate documented failures",
        ],
        "raw_arrays": "fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(output / "fields.npz", **arrays)
    (output / "README.md").write_text(
        "# Exact-logical 64x64 two-phase capillary comparison\n\n"
        "This experiment advances the periodic D2Q9 solver for 200 steps in "
        "both classical and exact-logical modes on a phase-amplitude-0.99 "
        "ellipse and its pressure-balanced circle control. The realized initial "
        "density contrast is about 160.6:1. The logical path uses NumPy "
        "amplitudes and exact logical streaming; it does not build or execute "
        "a Qiskit circuit. `validation.json` contains per-case physics gates, "
        "population/macroscopic agreement, and the logical resource reports. "
        "`fields.npz` preserves the initial conditions and final fields.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-lbm-hybrid-capillary-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_lbm_hybrid_capillary" / stamp
    report = run(output)
    summary = {
        "output": str(output),
        "gates": report["gates"],
        "cases": {
            label: {
                "classical_steps": case["classical"]["steps_completed"],
                "logical_exact_steps": case["logical_exact"]["steps_completed"],
                "max_errors": case["classical_vs_logical_max_abs_errors"],
                "logical_resources": case["logical_resource_report"]["resources"],
            }
            for label, case in report["cases"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
