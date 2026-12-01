"""Independent audit of a saved D1Q3 collision validation artifact.

This module deliberately does not import ``collision_increment`` or
``collision_validation``. It reloads their saved inputs and independently
recomputes the expanded BGK equations, invariants, local-channel comparisons,
and the fixed-channel witnesses from the saved evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


DEFAULT_ARTIFACT = (
    Path(__file__).resolve().parent
    / "increment_results"
    / "collision_validation"
    / "collision-validation-20261201-final"
)
VELOCITIES = np.array((0.0, -1.0, 1.0), dtype=np.float64)


def scalar_bgk(source: np.ndarray, omega: np.ndarray, coupled: bool) -> np.ndarray:
    """Independent nested-loop implementation of the documented BGK rule."""
    result = np.empty_like(source, dtype=np.float64)
    for cell in range(4):
        rho = [0.0, 0.0]
        momentum = [0.0, 0.0]
        for phase in range(2):
            for direction in range(3):
                rho[phase] += float(source[cell, direction, phase])
            momentum[phase] = float(source[cell, 2, phase] - source[cell, 1, phase])

        if coupled:
            divisor = sum(float(omega[p]) * rho[p] for p in range(2))
            shared = (
                sum(float(omega[p]) * momentum[p] for p in range(2)) / divisor
                if divisor > 0.0
                else 0.0
            )
        else:
            shared = 0.0

        for phase in range(2):
            if coupled:
                u = shared
            else:
                u = momentum[phase] / rho[phase] if rho[phase] else 0.0
            equilibrium = (
                rho[phase] * (2.0 / 3.0 - u * u),
                rho[phase] * (1.0 / 6.0 - u / 2.0 + u * u / 2.0),
                rho[phase] * (1.0 / 6.0 + u / 2.0 + u * u / 2.0),
            )
            for direction in range(3):
                old = float(source[cell, direction, phase])
                result[cell, direction, phase] = old + float(omega[phase]) * (
                    equilibrium[direction] - old
                )
    return result


def scalar_moments(populations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    density = np.zeros((4, 2), dtype=np.float64)
    momentum = np.zeros((4, 2), dtype=np.float64)
    for cell in range(4):
        for phase in range(2):
            for direction, velocity in enumerate(VELOCITIES):
                value = float(populations[cell, direction, phase])
                density[cell, phase] += value
                momentum[cell, phase] += velocity * value
    return density, momentum


def audit(artifact: Path = DEFAULT_ARTIFACT) -> dict[str, object]:
    report_path = artifact / "validation.json"
    arrays_path = artifact / "collision_cases.npz"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    with np.load(arrays_path, allow_pickle=False) as saved:
        source = saved["source"]
        target = saved["target"]
        previous_reference = saved["scalar_reference"]
        decoded = saved["custom_statevector_decoded"]
        mask = saved["custom_statevector_case_mask"].astype(bool)
        ratios = saved["density_ratio"]
        omegas = saved["omega"]
        coupled_modes = saved["coupled"].astype(bool)
        seeds = saved["seed"]
        velocities = saved["equilibrium_velocity"]
        case_types = saved["case_type"]

    if source.shape != (416, 4, 3, 2) or target.shape != source.shape:
        raise AssertionError(f"unexpected population array shape: {source.shape}")
    if int(mask.sum()) != 64:
        raise AssertionError("saved statevector selection is not the expected 64 cases")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise AssertionError("saved source/target contains non-finite values")
    if np.min(source) < 0.0 or np.min(target) < -1e-14:
        raise AssertionError("saved source or target violates nonnegativity")

    independent = np.stack(
        [scalar_bgk(source[i], omegas[i], bool(coupled_modes[i])) for i in range(len(source))]
    )
    np.testing.assert_allclose(previous_reference, independent, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(target, independent, rtol=2e-13, atol=2e-13)

    source_mass = np.stack([scalar_moments(item)[0] for item in source])
    target_mass = np.stack([scalar_moments(item)[0] for item in target])
    source_momentum = np.stack([scalar_moments(item)[1] for item in source])
    target_momentum = np.stack([scalar_moments(item)[1] for item in target])
    mass_error = float(np.max(np.abs(target_mass - source_mass)))
    delta_momentum = target_momentum - source_momentum
    momentum_error = max(
        float(np.max(np.abs(
            np.sum(delta_momentum[i], axis=1) if coupled_modes[i] else delta_momentum[i]
        )))
        for i in range(len(source))
    )
    target_reference_error = float(np.max(np.abs(target - independent)))

    selected_decoded = decoded[mask]
    if not np.isfinite(selected_decoded).all():
        raise AssertionError("selected statevector output contains a non-finite value")
    if not np.isnan(decoded[~mask]).all():
        raise AssertionError("unselected statevector rows should be marked unavailable")
    selected_reference = independent[mask]
    decoded_error = float(np.max(np.abs(selected_decoded - selected_reference)))
    decoded_mass_error = float(np.max(np.abs(
        np.stack([scalar_moments(item)[0] for item in selected_decoded])
        - source_mass[mask]
    )))

    sweep = report["sweep"]
    maxima = report["maxima"]
    if sweep["case_count"] != 416 or sweep["custom_statevector_cases"] != 64:
        raise AssertionError("validation.json case counts do not match the saved evidence")
    expected_ratios = np.array((1.0, 10.0, 100.0, 1000.0 / 1.2))
    if not np.allclose(np.unique(ratios), expected_ratios):
        raise AssertionError("saved density-ratio set does not match the reported sweep")
    if set(np.unique(case_types)) != {"equilibrium", "nonequilibrium"}:
        raise AssertionError("saved input classes are incomplete")
    if sorted(set(seeds[case_types == "nonequilibrium"])) != list(range(8)):
        raise AssertionError("saved nonequilibrium seed set does not match the report")
    if sorted(set(velocities[case_types == "equilibrium"])) != [
        -0.81, -0.5, 0.0, 0.5, 0.81
    ]:
        raise AssertionError("saved equilibrium velocity set does not match the report")

    np.testing.assert_allclose(
        target_reference_error,
        maxima["vector_target_vs_independent_scalar_abs_error"],
        rtol=0.0,
        atol=2e-15,
    )
    np.testing.assert_allclose(
        mass_error,
        maxima["local_phase_mass_conservation_abs_error"],
        rtol=0.0,
        atol=2e-15,
    )
    np.testing.assert_allclose(
        momentum_error,
        maxima["required_local_phase_or_mixture_momentum_abs_error"],
        rtol=0.0,
        atol=2e-15,
    )
    np.testing.assert_allclose(
        decoded_error,
        maxima["custom_statevector_decoded_vs_scalar_target_abs_error"],
        rtol=0.0,
        atol=2e-15,
    )
    np.testing.assert_allclose(
        decoded_mass_error,
        maxima["custom_statevector_decoded_phase_mass_abs_error"],
        rtol=0.0,
        atol=2e-15,
    )

    sim_rows = report["simulated_cases"]
    if [row["case_index"] for row in sim_rows] != np.flatnonzero(mask).tolist():
        raise AssertionError("per-case simulator report does not match the saved mask")
    norm_error = max(abs(float(row["quantum_probability_norm"]) - 1.0) for row in sim_rows)
    np.testing.assert_allclose(
        norm_error,
        maxima["custom_statevector_probability_normalization_abs_error"],
        rtol=0.0,
        atol=2e-16,
    )

    # Independently derive the balanced pure-amplitude obstruction.
    witness = report["fixed_cptp_channel_pure_amplitude_witness"]
    points = np.asarray(witness["sample_t"], dtype=np.float64)
    expected_probabilities = 5.0 / 24.0 + points / 2.0 - points * points / 2.0
    actual_probabilities = np.asarray(witness["target_probabilities"], dtype=np.float64)
    formula_error = float(np.max(np.abs(actual_probabilities - expected_probabilities)))
    np.testing.assert_allclose(actual_probabilities, expected_probabilities, rtol=0.0, atol=2e-14)
    np.testing.assert_allclose(
        formula_error,
        witness["max_abs_error_vs_derived_polynomial"],
        rtol=0.0,
        atol=2e-15,
    )
    coefficients = np.asarray(
        witness["quadratic_coefficients_constant_linear_quadratic"], dtype=np.float64
    )
    np.testing.assert_allclose(coefficients, (5.0 / 24.0, 0.5, -0.5), atol=1e-15)
    amplitude_norms = np.sqrt(points / 2.0) ** 2 + np.sqrt((1.0 - points) / 2.0) ** 2 + 0.5
    np.testing.assert_allclose(amplitude_norms, 1.0, atol=1e-15)

    return {
        "artifact": str(artifact),
        "case_count": int(len(source)),
        "statevector_case_count": int(mask.sum()),
        "independent_scalar_reference_max_abs_error": target_reference_error,
        "phase_mass_max_abs_error": mass_error,
        "required_momentum_max_abs_error": momentum_error,
        "decoded_channel_max_abs_error": decoded_error,
        "decoded_phase_mass_max_abs_error": decoded_mass_error,
        "reported_probability_norm_max_abs_error": norm_error,
        "fixed_channel_witness_quadratic_coefficient": float(coefficients[2]),
        "artifact_metrics_match_report": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    args = parser.parse_args()
    print(json.dumps(audit(args.artifact), indent=2))


if __name__ == "__main__":
    main()
