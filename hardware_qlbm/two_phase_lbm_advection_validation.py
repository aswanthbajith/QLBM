"""Prescribed-velocity planar-interface transport check for D2Q9 LBM."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm


ROOT = Path(__file__).resolve().parent
GRID_SIZE = 64
PHASE_AMPLITUDE = 0.99
VELOCITY_X = 0.05
STEPS = 20


def _zero_crossings(row: np.ndarray) -> list[float]:
    roots: list[float] = []
    for index, value in enumerate(np.asarray(row, dtype=np.float64)):
        next_index = (index + 1) % len(row)
        next_value = float(row[next_index])
        if value * next_value < 0.0:
            roots.append(index + abs(float(value)) / (abs(float(value)) + abs(next_value)))
    return roots


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    params = lbm.LBMParameters(
        rho_liquid=1.0,
        rho_gas=1.0,
        dynamic_viscosity_liquid=0.1,
        dynamic_viscosity_gas=0.1,
        mobility=1e-4,
        phase_coupling=1e-3,
        bulk_energy=0.01,
        gradient_energy=0.0325,
        max_mach=0.2,
    )
    interface_scale = np.sqrt(
        2.0 * params.gradient_energy / params.bulk_energy
    )
    x = np.arange(GRID_SIZE, dtype=np.float64)
    y = np.arange(GRID_SIZE, dtype=np.float64)
    wave_scale = GRID_SIZE / (2.0 * np.pi * interface_scale)
    initial_row = PHASE_AMPLITUDE * np.tanh(
        wave_scale * np.cos(2.0 * np.pi * x / GRID_SIZE)
    )
    phi_initial = np.broadcast_to(
        initial_row, (GRID_SIZE, GRID_SIZE)
    ).copy()
    velocity_initial = np.zeros(phi_initial.shape + (2,), dtype=np.float64)
    velocity_initial[..., 0] = VELOCITY_X
    state = lbm.initialize(phi_initial, velocity_initial, params=params)

    initial_crossings = _zero_crossings(phi_initial[GRID_SIZE // 2])
    max_speed = 0.0
    max_mach = 0.0
    max_step_mass_error = 0.0
    for _ in range(STEPS):
        state, diagnostics = lbm.step(state, params)
        max_speed = max(max_speed, diagnostics.max_speed)
        max_mach = max(max_mach, diagnostics.max_mach)
        max_step_mass_error = max(
            max_step_mass_error,
            abs(
                diagnostics.order_parameter_after
                - diagnostics.order_parameter_before
            ),
        )

    phi_final, _, velocity_final, _, _ = lbm.macros(state, params)
    final_row = phi_final[GRID_SIZE // 2]
    final_crossings = _zero_crossings(final_row)
    if len(initial_crossings) != 2 or len(final_crossings) != 2:
        raise AssertionError("periodic planar slab must retain two zero crossings")
    measured_shifts = [
        final - initial for initial, final in zip(initial_crossings, final_crossings)
    ]
    expected_shift = VELOCITY_X * STEPS
    exact_translated_row = PHASE_AMPLITUDE * np.tanh(
        wave_scale
        * np.cos(2.0 * np.pi * (x - expected_shift) / GRID_SIZE)
    )
    max_profile_error = float(np.max(np.abs(final_row - exact_translated_row)))
    rms_profile_error = float(
        np.sqrt(np.mean((final_row - exact_translated_row) ** 2))
    )
    flow_error = float(np.max(np.abs(velocity_final[..., 0] - VELOCITY_X)))
    transverse_velocity = float(np.max(np.abs(velocity_final[..., 1])))
    phase_mass_error = float(np.sum(phi_final) - np.sum(phi_initial))
    max_crossing_error = max(abs(value - expected_shift) for value in measured_shifts)

    if max_crossing_error > 0.02:
        raise AssertionError(
            f"interface displacement differs from uniform-flow translation by "
            f"{max_crossing_error:.4f} lattice units"
        )
    if max_profile_error > 0.005:
        raise AssertionError(
            f"translated phase profile maximum error {max_profile_error:.4g} exceeds 0.005"
        )
    if abs(phase_mass_error) > 1e-9 or max_step_mass_error > 1e-10:
        raise AssertionError("periodic interface translation failed phase-mass conservation")
    if float(np.min(phi_final)) < -1.0 or float(np.max(phi_final)) > 1.0:
        raise AssertionError("advected phase field left [-1, 1]")
    if flow_error > 1e-12 or transverse_velocity > 1e-12:
        raise AssertionError("prescribed uniform velocity was not retained")

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "periodic planar-interface transport agrees with the prescribed uniform-flow shift",
        "execution": "classical NumPy two-distribution SRT LBM; no quantum circuit, simulator, or QPU",
        "model_scope": "phase advection under prescribed uniform velocity; not coupled capillary-flow validation",
        "grid": [GRID_SIZE, GRID_SIZE],
        "steps": STEPS,
        "velocity": [VELOCITY_X, 0.0],
        "mach_number": max_mach,
        "interface_scale": interface_scale,
        "initial_crossings": initial_crossings,
        "final_crossings": final_crossings,
        "expected_displacement": expected_shift,
        "measured_displacements": measured_shifts,
        "maximum_crossing_error": max_crossing_error,
        "maximum_profile_error_against_analytic_translation": max_profile_error,
        "rms_profile_error_against_analytic_translation": rms_profile_error,
        "maximum_longitudinal_velocity_error": flow_error,
        "maximum_transverse_velocity": transverse_velocity,
        "maximum_speed": max_speed,
        "maximum_per_step_phase_mass_error": max_step_mass_error,
        "total_phase_mass_error": phase_mass_error,
        "final_phase_range": [float(np.min(phi_final)), float(np.max(phi_final))],
        "limitations": [
            "equal-density planar interface with externally prescribed uniform flow",
            "does not test capillary-driven motion, variable-density pressure coupling, curved interfaces, or wetting",
            "not a Qiskit simulator or physical QPU result",
        ],
        "raw_arrays": "planar_translation_fields.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "planar_translation_fields.npz",
        x=x,
        y=y,
        phi_initial=phi_initial,
        phi_final=phi_final,
        phi_final_analytic_translation=np.broadcast_to(
            exact_translated_row, (GRID_SIZE, GRID_SIZE)
        ),
        velocity_final=velocity_final,
    )
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# 64x64 prescribed-velocity planar-interface transport\n\n"
        "A periodic two-interface phase profile is initialized with equal phase "
        "densities and a uniform x velocity of 0.05 for 20 steps. The report "
        "compares both zero-crossing displacement and the final row profile with "
        "the analytic one-lattice-unit translation, and records flow and mass "
        "conservation. This validates phase transport under an imposed uniform "
        "velocity; it is not a capillary-driven, variable-density, or QPU result.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-lbm-advection-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_lbm_advection" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "expected_displacement": report["expected_displacement"],
                "measured_displacements": report["measured_displacements"],
                "maximum_crossing_error": report["maximum_crossing_error"],
                "maximum_profile_error": report[
                    "maximum_profile_error_against_analytic_translation"
                ],
                "phase_mass_error": report["total_phase_mass_error"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
