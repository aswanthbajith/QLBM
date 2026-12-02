"""Probe an experimental mass-conservative flux phase-bounds policy.

This records both a near-pure capillary ellipse and its pressure-balanced
circle control. It is a stabilization experiment, not a physical flux-law
validation or a claim that the high-density regime is stable.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm
import two_phase_lbm_high_density_capillary_validation as capillary_study


ROOT = Path(__file__).resolve().parent
AMPLITUDE = 0.9999


def run(output: Path) -> dict[str, object]:
    """Run the matched 64x64 ellipse/circle probe and preserve raw fields."""
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    params = replace(
        capillary_study._parameters(), phase_bounds_policy="mass_conservative_flux"
    )
    ellipse = capillary_study._profile(
        params,
        amplitude=AMPLITUDE,
        ellipticity=capillary_study.ELLIPTICITY,
    )
    circle = capillary_study._profile(
        params,
        amplitude=AMPLITUDE,
        ellipticity=0.0,
    )
    balanced_circle_pressure, pressure_diagnostics = lbm.capillary_pressure_balance(
        circle, params
    )

    cases: dict[str, dict[str, object]] = {}
    arrays: dict[str, np.ndarray] = {
        "ellipse_phase_initial": ellipse,
        "circle_control_phase_initial": circle,
        "circle_balanced_pressure_initial": balanced_circle_pressure,
    }
    for label, phase, pressure in (
        ("ellipse", ellipse, 0.0),
        ("circle_control", circle, balanced_circle_pressure),
    ):
        metrics, fields = capillary_study._run_horizon(
            label,
            phase,
            params,
            amplitude=AMPLITUDE,
            pressure=pressure,
        )
        cases[label] = metrics
        arrays.update(fields)

    gates: dict[str, bool] = {
        f"{label}_all_gates_pass": all(metrics["gates"].values())
        for label, metrics in cases.items()
    }
    gates["all_controls_pass"] = all(gates.values())
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            "experimental opt-in mass-conservative flux phase-bounds correction; "
            "ellipse completed 200 steps but the pressure-balanced circle "
            "failed the low-Mach gate on attempted step 11"
        ),
        "execution": "classical NumPy D2Q9; no quantum simulator, backend, noise model, or QPU",
        "model": (
            "two-distribution D2Q9 Cahn-Hilliard phase-field LBM, SRT collision, "
            "periodic streaming; a global bounded target is realized by periodic "
            "face fluxes and corresponding momentum transfer"
        ),
        "parameters": {
            "rho_liquid": params.rho_liquid,
            "rho_gas": params.rho_gas,
            "nominal_material_density_ratio": params.rho_liquid / params.rho_gas,
            "phase_amplitude": AMPLITUDE,
            "phase_bounds_policy": params.phase_bounds_policy,
            "mobility": params.mobility,
            "phase_coupling": params.phase_coupling,
            "bulk_energy": params.bulk_energy,
            "gradient_energy": params.gradient_energy,
        },
        "circle_pressure_balance_diagnostics": asdict(pressure_diagnostics),
        "cases": cases,
        "gates": gates,
        "limitations": [
            "the mass-constrained box target is a global classical projection, not a local kinetic collision or constitutive Cahn-Hilliard flux",
            "the periodic flux potential is solved globally by FFT",
            "the phase correction preserves order-parameter mass and first moment and applies a diffusive-density momentum flux; continuum consistency is not established",
            "the near-pure 64x64 ellipse and matched circle control must both pass before inferring capillary behavior; a successful ellipse alone is insufficient",
            "no independent transient NSCH continuum reference is compared",
            "no quantum simulator, backend, noise model, or physical QPU is used",
        ],
        "raw_arrays": "fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(output / "fields.npz", **arrays)
    (output / "README.md").write_text(
        "# Experimental mass-conservative flux bounds probe\n\n"
        "This experiment runs a near-pure 64x64 capillary ellipse and a matched "
        "pressure-balanced circle control at nominal material density ratio "
        "833.33:1 and phase amplitude 0.9999. The optional correction first "
        "computes a global mass-constrained box target, then solves a periodic "
        "Poisson problem for face fluxes and transfers momentum with the "
        "corresponding density flux. It is a classical numerical stabilization, "
        "not an established local physical interface flux. The ellipse "
        "completed 200 steps, but the pressure-balanced circle reached Mach "
        "0.883 on attempted step 11 and failed its control gate. Both controls "
        "and their limitations are recorded in `validation.json`; initial, "
        "checkpoint, and final fields are in `fields.npz`. No QPU was used.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-flux-bounds-amplitude-0p9999-%Y%m%dT%H%M%SZ"
    )
    output = (
        ROOT
        / "increment_results"
        / "two_phase_lbm_flux_bounds_probe"
        / stamp
    )
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "gates": report["gates"],
                "cases": {
                    label: {
                        "completed_steps": metrics["completed_steps"],
                        "failure": metrics["failure"],
                        "final_aspect_ratio": metrics["final_aspect_ratio"],
                        "relative_global_momentum_error": metrics[
                            "relative_global_momentum_error"
                        ],
                        "maximum_mach": metrics["maximum_mach"],
                        "final_phase_range": metrics["final_phase_range"],
                    }
                    for label, metrics in report["cases"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
