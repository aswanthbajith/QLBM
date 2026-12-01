"""Reproducible validation of the limited two-phase D1Q3 BGK channel.

The scalar reference below is intentionally written as nested Python loops and
expanded polynomials.  It does not call the vectorized target implementation.
The quantum-channel checks use the repository's exact custom NumPy statevector
simulator; they are not Qiskit, noisy-simulator, or physical-QPU results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import collision_increment as collision


ROOT = Path(__file__).resolve().parent
RATIOS = (1.0, 10.0, 100.0, 1000.0 / 1.2)
OMEGA_PAIRS = ((0.15, 0.25), (0.45, 0.85), (0.90, 0.60), (1.0, 1.0))
EQUILIBRIUM_VELOCITIES = (0.0, 0.5, -0.5, 0.81, -0.81)
NONEQUILIBRIUM_SEEDS = tuple(range(8))
CELL_DENSITY_PROFILE = np.array((0.75, 1.15, 0.95, 1.25), dtype=np.float64)
NULL_MOMENT_PERTURBATION = np.array((1.0, -0.5, -0.5), dtype=np.float64)


def equilibrium(rho: float, velocity: float) -> np.ndarray:
    """Return populations ordered as rest, left, right."""
    return np.array(
        (
            rho * (2.0 / 3.0 - velocity * velocity),
            rho * (1.0 / 6.0 - velocity / 2.0 + velocity * velocity / 2.0),
            rho * (1.0 / 6.0 + velocity / 2.0 + velocity * velocity / 2.0),
        ),
        dtype=np.float64,
    )


def scalar_reference(
    populations: np.ndarray, omega: tuple[float, float], coupled: bool
) -> np.ndarray:
    """Independent scalar BGK calculation over cells, phases, and directions."""
    result = np.empty_like(populations, dtype=np.float64)
    for cell in range(populations.shape[0]):
        density = [0.0, 0.0]
        momentum = [0.0, 0.0]
        for phase in range(2):
            for direction in range(3):
                density[phase] += float(populations[cell, direction, phase])
            momentum[phase] = (
                float(populations[cell, 2, phase])
                - float(populations[cell, 1, phase])
            )

        weighted_density = sum(omega[p] * density[p] for p in range(2))
        shared_velocity = (
            sum(omega[p] * momentum[p] for p in range(2)) / weighted_density
            if coupled and weighted_density > 0.0
            else 0.0
        )
        for phase in range(2):
            if coupled:
                velocity = shared_velocity
            else:
                velocity = momentum[phase] / density[phase] if density[phase] else 0.0
            rho = density[phase]
            target = (
                rho * (2.0 / 3.0 - velocity * velocity),
                rho * (1.0 / 6.0 - velocity / 2.0 + velocity * velocity / 2.0),
                rho * (1.0 / 6.0 + velocity / 2.0 + velocity * velocity / 2.0),
            )
            for direction in range(3):
                source_value = float(populations[cell, direction, phase])
                result[cell, direction, phase] = source_value + omega[phase] * (
                    target[direction] - source_value
                )
    return result


def make_equilibrium(ratio: float, velocity: float) -> np.ndarray:
    result = np.empty((4, 3, 2), dtype=np.float64)
    phase_density = (ratio, 1.0)
    for cell in range(4):
        for phase in range(2):
            result[cell, :, phase] = equilibrium(
                phase_density[phase] * CELL_DENSITY_PROFILE[cell], velocity
            )
    return result


def make_nonequilibrium(ratio: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    phase_density = (ratio, 1.0)
    result = np.empty((4, 3, 2), dtype=np.float64)
    for cell in range(4):
        for phase in range(2):
            rho = phase_density[phase] * CELL_DENSITY_PROFILE[cell]
            velocity = float(rng.uniform(-0.65, 0.65))
            amplitude = float(rng.uniform(-0.015, 0.015)) * rho
            result[cell, :, phase] = (
                equilibrium(rho, velocity)
                + amplitude * NULL_MOMENT_PERTURBATION
            )
    if np.min(result) <= 0.0:
        raise AssertionError("controlled nonequilibrium generator lost positivity")
    return result


def local_moments(populations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute phase density and momentum with explicit loops."""
    density = np.zeros((populations.shape[0], 2), dtype=np.float64)
    momentum = np.zeros_like(density)
    for cell in range(populations.shape[0]):
        for phase in range(2):
            for direction in range(3):
                value = float(populations[cell, direction, phase])
                density[cell, phase] += value
                if direction == 1:
                    momentum[cell, phase] -= value
                elif direction == 2:
                    momentum[cell, phase] += value
    return density, momentum


def population_map_linearity_witness() -> dict[str, object]:
    """Return a witness against one fixed stochastic map on populations."""
    plus_profile = equilibrium(1.0, 0.5)
    minus_profile = equilibrium(1.0, -0.5)
    plus = np.broadcast_to(plus_profile[None, :, None], (4, 3, 2)).copy()
    minus = np.broadcast_to(minus_profile[None, :, None], (4, 3, 2)).copy()
    midpoint = (plus + minus) / 2.0
    omega = OMEGA_PAIRS[1]
    image_of_midpoint = collision.bgk1(midpoint, omega, coupled=True)
    midpoint_of_images = (
        collision.bgk1(plus, omega, coupled=True)
        + collision.bgk1(minus, omega, coupled=True)
    ) / 2.0
    return {
        "input_plus_velocity": 0.5,
        "input_minus_velocity": -0.5,
        "equilibrium_plus_rest_left_right": plus_profile.tolist(),
        "equilibrium_minus_rest_left_right": minus_profile.tolist(),
        "positive_midpoint_rest_left_right": midpoint[0, :, 0].tolist(),
        "omega": list(omega),
        "max_abs_difference_F_of_midpoint_vs_midpoint_of_F": float(
            np.max(np.abs(image_of_midpoint - midpoint_of_images))
        ),
        "interpretation": (
            "BGK is not one fixed stochastic matrix acting linearly on the classical "
            "population vector. This population-mixture argument alone does not rule "
            "out every channel acting on coherent pure amplitude encodings."
        ),
    }


def pure_amplitude_fixed_channel_witness() -> dict[str, object]:
    """Check a nonlinear target against the response form of any fixed channel.

    The balanced pure input has two variable liquid amplitudes and one fixed gas
    amplitude.  Any fixed trace-preserving channel followed by a population
    measurement gives a quadratic form in those amplitudes, hence a linear
    combination of 1, t, sqrt(t), sqrt(1-t), and sqrt(t*(1-t)).  The target below
    is a genuine quadratic polynomial with a nonzero t**2 term and is not in that
    function span.
    """
    points = np.array((0.0, 0.25, 0.5, 0.75, 1.0), dtype=np.float64)
    actual: list[float] = []
    expected: list[float] = []
    for t in points:
        source = np.zeros((4, 3, 2), dtype=np.float64)
        source[0, 1, 0] = t       # liquid moving left
        source[0, 2, 0] = 1.0 - t # liquid moving right
        source[0, 0, 1] = 1.0     # gas at rest
        target = collision.bgk1(source, omega=(1.0, 1.0), coupled=True)
        actual.append(float(target[0, 0, 0] / 2.0))
        expected.append(float(5.0 / 24.0 + t / 2.0 - t * t / 2.0))
    max_formula_error = float(np.max(np.abs(np.asarray(actual) - expected)))
    if max_formula_error > 2e-14:
        raise AssertionError("pure-amplitude collision witness formula mismatch")
    return {
        "encoding": "balanced pure amplitude state with fixed phase masses M_liquid=M_gas=1",
        "source_family": "liquid f=(rest=0,left=t,right=1-t); gas f=(rest=1,left=0,right=0), all at one cell",
        "omega": [1.0, 1.0],
        "coupling": "relaxation-weighted shared velocity; u=(1-2*t)/2",
        "input_amplitudes": "(sqrt(t/2), sqrt((1-t)/2), sqrt(1/2)) on liquid-left, liquid-right, gas-rest basis states",
        "measured_output": "balanced quantum probability for liquid-rest after collision",
        "target_probability_polynomial": "5/24 + t/2 - t^2/2",
        "quadratic_coefficients_constant_linear_quadratic": [5.0 / 24.0, 0.5, -0.5],
        "sample_t": points.tolist(),
        "target_probabilities": actual,
        "max_abs_error_vs_derived_polynomial": max_formula_error,
        "fixed_channel_response_form": "a*t + b*(1-t) + c + d*sqrt(t*(1-t)) + e*sqrt(t) + g*sqrt(1-t)",
        "interpretation": (
            "For this family, any fixed deterministic CPTP channel followed by the "
            "specified population measurement has the stated quadratic-form response. "
            "That function span cannot equal the target's nonzero t^2 polynomial for "
            "all t. This rules out a single fixed CPTP channel without postselection "
            "on the chosen balanced pure-amplitude encoding; it does not rule out "
            "postselection, arithmetic ancillas, classical conditioning, or hybrid updates."
        ),
    }


def run_validation(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output path: {output}")

    sources: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    references: list[np.ndarray] = []
    simulated: list[np.ndarray] = []
    sim_mask: list[bool] = []
    ratios: list[float] = []
    omegas: list[tuple[float, float]] = []
    coupled_flags: list[bool] = []
    seed_values: list[int] = []
    velocities: list[float] = []
    kinds: list[str] = []
    case_summaries: list[dict[str, object]] = []

    max_reference_error = 0.0
    max_phase_mass_error = 0.0
    max_required_momentum_error = 0.0
    max_simulation_target_error = 0.0
    max_quantum_probability_error = 0.0
    max_simulated_phase_mass_error = 0.0
    max_minimum_target = float("inf")
    simulated_count = 0
    case_index = 0

    for ratio in RATIOS:
        for omega in OMEGA_PAIRS:
            for coupled in (False, True):
                cases: list[tuple[str, int, float, np.ndarray]] = []
                for velocity in EQUILIBRIUM_VELOCITIES:
                    cases.append(
                        ("equilibrium", -1, velocity, make_equilibrium(ratio, velocity))
                    )
                for seed in NONEQUILIBRIUM_SEEDS:
                    cases.append(("nonequilibrium", seed, float("nan"), make_nonequilibrium(ratio, seed)))

                for kind, seed, velocity, source in cases:
                    target = collision.bgk1(source, omega, coupled)
                    reference = scalar_reference(source, omega, coupled)
                    np.testing.assert_allclose(target, reference, rtol=2e-13, atol=2e-13)
                    if np.min(target) < -1e-14:
                        raise AssertionError("BGK returned a negative target in supported suite")

                    source_density, source_momentum = local_moments(source)
                    target_density, target_momentum = local_moments(target)
                    phase_mass_error = float(np.max(np.abs(target_density - source_density)))
                    momentum_delta = target_momentum - source_momentum
                    required_momentum = (
                        np.sum(momentum_delta, axis=1) if coupled else momentum_delta
                    )
                    momentum_error = float(np.max(np.abs(required_momentum)))

                    run_simulator = (
                        kind == "nonequilibrium" and seed == 0
                    ) or (kind == "equilibrium" and velocity == 0.5)
                    quantum_error = 0.0
                    sim_mass_error = 0.0
                    if run_simulator:
                        decoded, resources = collision.simulate(
                            collision.flat1(source),
                            collision.flat1(target),
                            5,
                            (1, 2),
                            collision.groups1(),
                        )
                        decoded = collision.unflat1(decoded)
                        np.testing.assert_allclose(decoded, reference, rtol=2e-11, atol=2e-12)
                        if abs(resources["norm"] - 1.0) > 2e-12:
                            raise AssertionError("quantum probability marginal is not normalized")
                        decoded_density, _ = local_moments(decoded)
                        sim_mass_error = float(np.max(np.abs(decoded_density - source_density)))
                        quantum_error = float(np.max(np.abs(decoded - reference)))
                        max_simulation_target_error = max(max_simulation_target_error, quantum_error)
                        max_quantum_probability_error = max(
                            max_quantum_probability_error, abs(resources["norm"] - 1.0)
                        )
                        max_simulated_phase_mass_error = max(
                            max_simulated_phase_mass_error, sim_mass_error
                        )
                        simulated_count += 1
                        simulated.append(decoded)
                        sim_mask.append(True)
                        case_summaries.append(
                            {
                                "case_index": case_index,
                                "type": kind,
                                "ratio": ratio,
                                "omega": list(omega),
                                "coupled": coupled,
                                "seed": seed,
                                "velocity": velocity if kind == "equilibrium" else None,
                                "quantum_probability_norm": resources["norm"],
                                "decoded_target_max_abs_error": quantum_error,
                                "decoded_phase_mass_max_abs_error": sim_mass_error,
                                "qubits": resources["qubits"],
                                "prep_gates": resources["prep"],
                                "collision_gates": resources["collision"],
                            }
                        )
                    else:
                        simulated.append(np.full_like(source, np.nan))
                        sim_mask.append(False)

                    sources.append(source)
                    targets.append(target)
                    references.append(reference)
                    ratios.append(ratio)
                    omegas.append(omega)
                    coupled_flags.append(coupled)
                    seed_values.append(seed)
                    velocities.append(velocity)
                    kinds.append(kind)
                    max_reference_error = max(
                        max_reference_error, float(np.max(np.abs(target - reference)))
                    )
                    max_phase_mass_error = max(max_phase_mass_error, phase_mass_error)
                    max_required_momentum_error = max(
                        max_required_momentum_error, momentum_error
                    )
                    max_minimum_target = min(max_minimum_target, float(np.min(target)))
                    case_index += 1

    # Explicitly verify that the implementation rejects a nonnegative input
    # whose moment implies an equilibrium outside the positive low-Mach domain.
    high_velocity_source = np.zeros((4, 3, 2), dtype=np.float64)
    high_velocity_source[:, 0, :] = 0.1
    high_velocity_source[:, 2, :] = 0.9
    high_velocity_rejected = False
    try:
        collision.bgk1(high_velocity_source, (1.0, 1.0), coupled=False)
    except ValueError as error:
        high_velocity_rejected = "negative BGK target" in str(error)
    if not high_velocity_rejected:
        raise AssertionError("high-velocity nonpositive equilibrium was not rejected")

    population_witness = population_map_linearity_witness()
    if population_witness["max_abs_difference_F_of_midpoint_vs_midpoint_of_F"] <= 1e-3:
        raise AssertionError("the stochastic population-map witness did not separate")
    channel_witness = pure_amplitude_fixed_channel_witness()
    if channel_witness["quadratic_coefficients_constant_linear_quadratic"][2] == 0.0:
        raise AssertionError("the pure-amplitude fixed-channel witness lost its quadratic term")

    output.mkdir(parents=True, exist_ok=False)
    arrays_path = output / "collision_cases.npz"
    np.savez_compressed(
        arrays_path,
        source=np.stack(sources),
        target=np.stack(targets),
        scalar_reference=np.stack(references),
        custom_statevector_decoded=np.stack(simulated),
        custom_statevector_case_mask=np.asarray(sim_mask, dtype=np.bool_),
        density_ratio=np.asarray(ratios, dtype=np.float64),
        omega=np.asarray(omegas, dtype=np.float64),
        coupled=np.asarray(coupled_flags, dtype=np.bool_),
        seed=np.asarray(seed_values, dtype=np.int64),
        equilibrium_velocity=np.asarray(velocities, dtype=np.float64),
        case_type=np.asarray(kinds, dtype="U16"),
        cell_density_profile=CELL_DENSITY_PROFILE,
        equilibrium_velocities=np.asarray(EQUILIBRIUM_VELOCITIES),
        nonequilibrium_seeds=np.asarray(NONEQUILIBRIUM_SEEDS),
        omega_pairs=np.asarray(OMEGA_PAIRS),
    )

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Numerically validated for the stated discrete D1Q3 map and exact local channel simulator",
        "execution": "NumPy collision target, independent scalar Python reference, and custom exact NumPy statevector dilation; no Qiskit simulator, noisy simulator, or physical QPU",
        "model": {
            "velocities": [0, -1, 1],
            "phase_order": ["liquid", "gas"],
            "equilibrium": "rho*(2/3-u^2, 1/6-u/2+u^2/2, 1/6+u/2+u^2/2) in rest,left,right order",
            "coupled_velocity": "sum_p omega[p]*j[p] / sum_p omega[p]*rho[p]",
            "uncoupled_velocity": "j[p] / rho[p]",
            "assumption": "isothermal second-order low-Mach BGK; no force, interface closure, surface tension, or boundary model",
            "positive_equilibrium_domain": "abs(u) <= sqrt(2/3) for nonnegative rest population",
        },
        "sweep": {
            "case_count": case_index,
            "density_ratios": list(RATIOS),
            "omega_pairs": [list(pair) for pair in OMEGA_PAIRS],
            "coupled_modes": [False, True],
            "equilibrium_velocities": list(EQUILIBRIUM_VELOCITIES),
            "nonequilibrium_seeds": list(NONEQUILIBRIUM_SEEDS),
            "nonequilibrium_generator": "equilibrium populations at seeded velocities in [-0.65,0.65] plus seeded null-mass/null-momentum perturbations in [-0.015,0.015]*rho",
            "custom_statevector_cases": simulated_count,
            "statevector_case_selection": "For every ratio, omega pair, and coupling mode: equilibrium u=0.5 and nonequilibrium seed 0",
            "raw_arrays": arrays_path.name,
        },
        "maxima": {
            "vector_target_vs_independent_scalar_abs_error": max_reference_error,
            "local_phase_mass_conservation_abs_error": max_phase_mass_error,
            "required_local_phase_or_mixture_momentum_abs_error": max_required_momentum_error,
            "custom_statevector_decoded_vs_scalar_target_abs_error": max_simulation_target_error,
            "custom_statevector_probability_normalization_abs_error": max_quantum_probability_error,
            "custom_statevector_decoded_phase_mass_abs_error": max_simulated_phase_mass_error,
            "minimum_target_population": max_minimum_target,
        },
        "high_velocity_positivity_guard": {
            "nonnegative_input_velocity": 0.9,
            "target_rejected": high_velocity_rejected,
        },
        "fixed_stochastic_population_map_witness": population_witness,
        "fixed_cptp_channel_pure_amplitude_witness": channel_witness,
        "phase_mass_and_quantum_probability": "Reports separately: probability norm is one; physical phase masses are checked after decode using externally known phase scales.",
        "dissipation_and_reversibility": "The fixed-T system-plus-environment gate dilation is unitary while environment is retained. The reduced system channel is dissipative after ignoring environment. The full adaptive BGK procedure is hybrid because its target and T depend classically on the known populations.",
        "postselection": "None in the local channel simulation; environment is marginalized.",
        "physical_validation": "No physical hydrodynamic closure or hardware validation is claimed.",
        "simulated_cases": case_summaries,
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Reproducible D1Q3 collision validation\n\n"
        "`collision_cases.npz` stores every source, BGK target, independent scalar reference, and the selected exact custom-statevector outputs. `validation.json` records the parameter sweep, seeds, numerical maxima, conservation checks, and model limits. The simulator is local NumPy code; these results are not noisy-simulator or physical-QPU measurements.\n"
    , encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new output directory; an existing path is never overwritten")
    args = parser.parse_args()
    if args.out is None:
        stamp = datetime.now(timezone.utc).strftime("collision-validation-%Y%m%dT%H%M%SZ")
        output = ROOT / "increment_results" / "collision_validation" / stamp
    else:
        output = args.out
    report = run_validation(output)
    print(json.dumps({
        "output": str(output),
        "case_count": report["sweep"]["case_count"],
        "custom_statevector_cases": report["sweep"]["custom_statevector_cases"],
        "maxima": report["maxima"],
        "fixed_stochastic_population_map_difference": report["fixed_stochastic_population_map_witness"]["max_abs_difference_F_of_midpoint_vs_midpoint_of_F"],
        "pure_amplitude_channel_quadratic_coefficient": report["fixed_cptp_channel_pure_amplitude_witness"]["quadratic_coefficients_constant_linear_quadratic"][2],
    }, indent=2))


if __name__ == "__main__":
    main()
