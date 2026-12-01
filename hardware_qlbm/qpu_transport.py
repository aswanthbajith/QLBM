"""Five-qubit D1Q3 phase-balanced periodic transport experiment suite.

The offline path prepares exact logical circuits and verifies them against a
separate index-based classical transport reference. Optional IBM Runtime code
is only reached when a backend is explicitly requested; submission additionally
requires the explicit ``--submit`` flag.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np

import collision_increment as c
import experiment as e
import streaming_optimization as so


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "increment_results" / "qpu_transport"
STEPS = (0, 1, 2, 3)
Z_95 = 1.959963984540054

# Positive, non-equilibrium profiles indexed [x, velocity, phase]. Every cell,
# valid D1Q3 direction, and phase is represented in the prepared state.
PROFILE = np.array(
    [
        [[8, 2], [1, 5], [2, 3]],
        [[3, 4], [6, 1], [2, 4]],
        [[2, 3], [1, 7], [5, 2]],
        [[6, 5], [2, 2], [4, 1]],
    ],
    dtype=np.float64,
)

SCENARIOS = (
    {
        "name": "mixed_equal_phase_mass",
        "phase_masses": (1.0, 1.0),
        "description": "Nonuniform mixed liquid/gas populations with equal physical phase masses.",
    },
    {
        "name": "mixed_density_ratio_10_to_1",
        "phase_masses": (10.0, 1.0),
        "description": "Same mixed profile with a 10:1 liquid-to-gas physical mass ratio.",
    },
    {
        "name": "mixed_mass_contrast_1000_to_1p2",
        "phase_masses": (1000.0, 1.2),
        "description": "High-contrast encoding stress case; not a calibrated water/air model.",
    },
)


def make_populations(phase_masses: tuple[float, float]) -> np.ndarray:
    """Return a reproducible positive ``f[x, v, phase]`` population field."""
    masses = np.asarray(phase_masses, dtype=np.float64)
    if masses.shape != (2,) or not np.isfinite(masses).all() or np.any(masses <= 0.0):
        raise ValueError("phase_masses must contain two positive finite values")
    populations = np.empty_like(PROFILE)
    for phase in (0, 1):
        shape = PROFILE[:, :, phase]
        populations[:, :, phase] = masses[phase] * shape / shape.sum()
    return populations


def classical_stream(populations: np.ndarray) -> np.ndarray:
    """Independent coordinate-index implementation of periodic D1Q3 streaming."""
    source = np.asarray(populations)
    if source.shape != (4, 3, 2):
        raise ValueError("expected a 4-cell D1Q3 field with two phases")
    destination = np.zeros_like(source)
    velocity = (0, -1, 1)
    for x in range(4):
        for direction in range(3):
            target_x = (x + velocity[direction]) % 4
            for phase in (0, 1):
                destination[target_x, direction, phase] = source[x, direction, phase]
    return destination


def _basis_destination(index: int) -> int:
    """Independent five-bit address mapping, including invalid direction 3."""
    phase = index & 1
    direction = (index >> 1) & 3
    x = (index >> 3) & 3
    if direction == 0:
        target_x = x
    elif direction == 1:
        target_x = (x - 1) % 4
    elif direction == 2:
        target_x = (x + 1) % 4
    else:
        return index
    return e.idx1(target_x, direction, phase)


def _classical_state_stream(state: np.ndarray) -> np.ndarray:
    source = np.asarray(state)
    result = np.zeros_like(source)
    for address, amplitude in enumerate(source):
        result[_basis_destination(address)] = amplitude
    return result


def verify_streaming_invariants() -> dict[str, object]:
    """Check basis mapping, invalid codes, inverse, four-step cycle, and superpositions."""
    gates = e.periodic()
    checked_valid = 0
    checked_invalid = 0
    for index in range(32):
        basis = np.zeros(32, dtype=np.complex128)
        basis[index] = 1.0
        actual = e.evolve(basis.copy(), gates)
        expected = np.zeros_like(basis)
        expected[_basis_destination(index)] = 1.0
        np.testing.assert_array_equal(actual, expected)

        inverse = e.evolve(actual.copy(), list(reversed(gates)))
        np.testing.assert_array_equal(inverse, basis)
        cycle = e.evolve(basis.copy(), gates * 4)
        np.testing.assert_array_equal(cycle, basis)
        if ((index >> 1) & 3) == 3:
            checked_invalid += 1
        else:
            checked_valid += 1

    rng = np.random.default_rng(20261201)
    valid_addresses = [e.idx1(x, v, p) for x in range(4) for v in range(3) for p in (0, 1)]
    source = np.zeros(32, dtype=np.complex128)
    source[valid_addresses] = rng.normal(size=len(valid_addresses)) + 1j * rng.normal(size=len(valid_addresses))
    source /= np.linalg.norm(source)
    max_error = 0.0
    superpositions_checked = 0
    for steps in STEPS:
        actual = e.evolve(source.copy(), gates * steps)
        expected = source.copy()
        for _ in range(steps):
            expected = _classical_state_stream(expected)
        error = float(np.max(np.abs(actual - expected)))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-15)
        max_error = max(max_error, error)
        superpositions_checked += 1

    return {
        "all_five_qubit_basis_states_checked": 32,
        "valid_d1q3_basis_states_checked": checked_valid,
        "invalid_direction_basis_states_checked": checked_invalid,
        "invalid_direction_encoding": "direction code 3 is identity under the circuit and reference",
        "single_step_inverse_checked_on_all_basis_states": True,
        "four_periodic_steps_identity_checked_on_all_basis_states": True,
        "valid_complex_superposition_steps_checked": superpositions_checked,
        "valid_complex_superposition_max_amplitude_error": max_error,
    }


def wilson_interval(successes: float, trials: int) -> tuple[float, float]:
    """Two-sided pointwise 95% Wilson interval for an outcome probability."""
    if trials <= 0 or not 0.0 <= successes <= trials:
        raise ValueError("Wilson inputs require 0 <= successes <= trials and trials > 0")
    p = successes / trials
    denominator = 1.0 + Z_95 * Z_95 / trials
    center = (p + Z_95 * Z_95 / (2.0 * trials)) / denominator
    radius = Z_95 * math.sqrt(p * (1.0 - p) / trials + Z_95 * Z_95 / (4.0 * trials * trials)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def minimum_shots_for_relative_wilson_halfwidth(
    probability: float, relative_halfwidth: float = 0.05
) -> int:
    """Smallest N whose 95% Wilson interval stays within the requested relative error."""
    if not 0.0 < probability < 1.0 or not 0.0 < relative_halfwidth < 1.0:
        raise ValueError("probability and relative_halfwidth must be between zero and one")

    def adequate(trials: int) -> bool:
        low, high = wilson_interval(probability * trials, trials)
        return max(probability - low, high - probability) <= probability * relative_halfwidth

    low, high = 1, max(2, int(math.ceil(Z_95 * Z_95 * (1.0 - probability) / (probability * relative_halfwidth**2))))
    while not adequate(high):
        high *= 2
    while low < high:
        middle = (low + high) // 2
        if adequate(middle):
            high = middle
        else:
            low = middle + 1
    return low


def sampling_design() -> dict[str, object]:
    """Compare phase-balanced readout with raw total-mass normalization."""
    liquid_mass, gas_mass = SCENARIOS[-1]["phase_masses"]
    natural_gas_probability = gas_mass / (liquid_mass + gas_mass)
    shots = 8192
    natural_interval = wilson_interval(natural_gas_probability * shots, shots)
    balanced_interval = wilson_interval(0.5 * shots, shots)
    return {
        "large_contrast_case": "mixed_mass_contrast_1000_to_1p2",
        "physical_phase_masses": [liquid_mass, gas_mass],
        "natural_total_mass_gas_probability": natural_gas_probability,
        "phase_balanced_quantum_probability_per_phase": 0.5,
        "shots_for_comparison": shots,
        "expected_natural_gas_counts": shots * natural_gas_probability,
        "expected_balanced_gas_counts": shots / 2.0,
        "expected_count_95pct_wilson_interval_natural_gas_probability": list(natural_interval),
        "expected_count_95pct_wilson_interval_balanced_phase_probability": list(balanced_interval),
        "minimum_shots_for_5pct_relative_95pct_wilson_halfwidth_natural_gas": minimum_shots_for_relative_wilson_halfwidth(natural_gas_probability),
        "minimum_shots_for_5pct_relative_95pct_wilson_halfwidth_phase_balanced": minimum_shots_for_relative_wilson_halfwidth(0.5),
        "interpretation": "Balanced encoding increases small-phase samples only when phase masses are known for decoding; this is a sampling comparison, not a quantum-advantage result.",
    }


def prepare_suite() -> tuple[list[dict[str, object]], dict[str, object], dict[str, np.ndarray]]:
    """Build and validate three scenarios at zero through three stream steps."""
    invariant_report = verify_streaming_invariants()
    specs: list[dict[str, object]] = []
    trajectories = np.zeros((len(SCENARIOS), len(STEPS), 4, 3, 2), dtype=np.float64)
    quantum_probabilities = np.zeros((len(SCENARIOS), len(STEPS), 32), dtype=np.float64)
    classical_probabilities = np.zeros_like(quantum_probabilities)
    phase_masses_all = np.zeros((len(SCENARIOS), 2), dtype=np.float64)
    max_probability_error = 0.0
    max_population_error = 0.0
    max_tvd = 0.0

    for scenario_index, scenario in enumerate(SCENARIOS):
        initial = make_populations(scenario["phase_masses"])
        source = c.flat1(initial)
        masses = initial.sum(axis=(0, 1))
        phase_masses_all[scenario_index] = masses
        encoded = e.encode(source, balanced=True)
        prepared = e.prep(encoded)
        phase_probabilities = [float(encoded[np.arange(32) % 2 == phase].sum()) for phase in (0, 1)]
        np.testing.assert_allclose(phase_probabilities, [0.5, 0.5], rtol=0.0, atol=1e-14)

        reference = initial.copy()
        for steps in STEPS:
            if steps:
                reference = classical_stream(reference)
            gates = prepared + e.periodic() * steps
            state = e.init_state(5, gates)
            actual_probability = np.abs(state) ** 2
            expected_probability = e.encode(c.flat1(reference), balanced=True)
            decoded = c.unflat1(e.decode(actual_probability, masses, balanced=True))
            population_error = float(np.max(np.abs(decoded - reference)))
            probability_error = float(np.max(np.abs(actual_probability - expected_probability)))
            tvd = float(0.5 * np.abs(actual_probability - expected_probability).sum())
            np.testing.assert_allclose(actual_probability, expected_probability, rtol=1e-12, atol=2e-14)
            np.testing.assert_allclose(decoded, reference, rtol=1e-12, atol=2e-12)

            trajectories[scenario_index, steps] = decoded
            quantum_probabilities[scenario_index, steps] = actual_probability
            classical_probabilities[scenario_index, steps] = expected_probability
            max_probability_error = max(max_probability_error, probability_error)
            max_population_error = max(max_population_error, population_error)
            max_tvd = max(max_tvd, tvd)
            resources = so.logical_metrics(gates, system_qubits=5, work_ancillas=0)
            specs.append(
                {
                    "name": f"{scenario['name']}_stream_{steps}",
                    "scenario": scenario["name"],
                    "scenario_description": scenario["description"],
                    "qubits": 5,
                    "measurement_bits": 5,
                    "steps": steps,
                    "phase_masses": masses.tolist(),
                    "natural_total_mass_phase_probabilities": (masses / masses.sum()).tolist(),
                    "phase_balanced_quantum_probabilities": phase_probabilities,
                    "state_preparation_gates": len(prepared),
                    "streaming_gates": len(e.periodic()) * steps,
                    "logical_resources": resources,
                    "gates": [[target, list(controls), list(values), angle] for target, controls, values, angle in gates],
                    "ideal_probability": actual_probability.tolist(),
                    "classical_reference_probability": expected_probability.tolist(),
                    "classical_reference_populations_x_v_phase": reference.tolist(),
                    "max_probability_abs_error": probability_error,
                    "max_population_abs_error": population_error,
                    "total_variation_distance": tvd,
                }
            )

    report: dict[str, object] = {
        "scope": "five-qubit D1Q3 state preparation and periodic transport only; collision is intentionally excluded",
        "execution": "local NumPy logical-gate statevector against an independent coordinate-index classical reference; no QPU",
        "status": "Numerically validated",
        "case_count": len(specs),
        "scenario_count": len(SCENARIOS),
        "steps_per_scenario": list(STEPS),
        "encoding": {
            "address": "index = 8*x + 2*velocity + phase; q0=phase, q1:q2=velocity, q3:q4=position",
            "velocity_codes": {"0": "rest", "1": "left", "2": "right", "3": "invalid; circuit leaves it unchanged"},
            "phase_balancing": "each nonempty phase is normalized to quantum probability 1/2; decode each phase with 2 times its known physical phase mass",
        },
        "exact_streaming_checks": invariant_report,
        "max_probability_abs_error_vs_classical_reference": max_probability_error,
        "max_population_abs_error_after_physical_mass_decode": max_population_error,
        "max_total_variation_distance": max_tvd,
        "logical_resource_scope": "state-preparation and controlled-X logical gate list; terminal measurement is recorded separately; no native synthesis or routing claim",
        "measurement_bits_per_circuit": 5,
        "native_qiskit_synthesis": {
            "qiskit_installed": importlib.util.find_spec("qiskit") is not None,
            "qiskit_ibm_runtime_installed": importlib.util.find_spec("qiskit_ibm_runtime") is not None,
            "status": "Blocked by an identified technical limitation",
            "backend_query": "not run; local SDK/runtime is unavailable",
            "physical_job_id": None,
        },
        "noisy_simulation": "Not implemented",
        "physical_hardware": "Blocked by an identified technical limitation",
        "sampling_design": sampling_design(),
        "limitations": [
            "This experiment contains state preparation, periodic streaming, and final measurement only; it has no collision or adaptive time-step feedback.",
            "Per-phase decoding assumes known physical phase masses. Balanced quantum probability does not prove physical mass conservation.",
            "Logical gate counts and ASAP depth are not native hardware resource estimates.",
            "No noise model, backend calibration, physical job, or QPU measurement was used.",
        ],
    }
    arrays = {
        "scenario_names": np.asarray([scenario["name"] for scenario in SCENARIOS]),
        "steps": np.asarray(STEPS, dtype=np.int64),
        "phase_masses": phase_masses_all,
        "populations_x_v_phase": trajectories,
        "quantum_probabilities": quantum_probabilities,
        "classical_reference_probabilities": classical_probabilities,
    }
    return specs, report, arrays


def analyze_counts(counts: np.ndarray, spec: dict[str, object]) -> dict[str, object]:
    """Analyze raw outcomes without invalid-state renormalization or postselection.

    Momentum intervals use a pointwise normal approximation with the empirical
    multinomial variance of the per-shot physical-momentum score. They are
    diagnostic intervals, not a device-noise model or hardware result.
    """
    counts = np.asarray(counts, dtype=np.int64)
    if counts.shape != (32,) or np.any(counts < 0):
        raise ValueError("counts must be a nonnegative vector of 32 basis outcomes")
    shots = int(counts.sum())
    if shots <= 0:
        raise ValueError("at least one shot is required")
    observed = counts / float(shots)
    addresses = np.arange(32)
    phases = addresses & 1
    directions = (addresses >> 1) & 3
    valid = directions != 3
    masses = np.asarray(spec["phase_masses"], dtype=np.float64)
    ideal = np.asarray(spec["ideal_probability"], dtype=np.float64)
    decoded = c.unflat1(e.decode(observed * valid, masses, balanced=True))
    phase_counts = [int(counts[(np.arange(32) % 2 == phase) & valid].sum()) for phase in (0, 1)]
    phase_intervals = []
    for phase in (0, 1):
        low, high = wilson_interval(phase_counts[phase], shots)
        phase_intervals.append([float(2.0 * masses[phase] * low), float(2.0 * masses[phase] * high)])

    reference = np.asarray(spec["classical_reference_populations_x_v_phase"], dtype=np.float64)
    if reference.shape != (4, 3, 2):
        raise ValueError("classical reference populations must have shape (4, 3, 2)")
    expected_phase_masses = reference.sum(axis=(0, 1))
    expected_phase_momenta = np.einsum("xvp,v->p", reference, c.C)
    observed_phase_masses = decoded.sum(axis=(0, 1))
    observed_phase_momenta = np.einsum("xvp,v->p", decoded, c.C)

    velocity = np.array([0.0, -1.0, 1.0, 0.0])[directions]
    phase_momentum_scores = []
    for phase in (0, 1):
        in_phase = (phases == phase) & valid
        scale = 2.0 * masses[phase]
        phase_momentum_scores.append(np.where(in_phase, scale * velocity, 0.0))

    def normal_mean_interval(score: np.ndarray) -> list[float]:
        mean = float(np.dot(observed, score))
        second_moment = float(np.dot(observed, score * score))
        standard_error = math.sqrt(max(0.0, second_moment - mean * mean) / shots)
        return [mean - Z_95 * standard_error, mean + Z_95 * standard_error]

    phase_momentum_intervals = [normal_mean_interval(score) for score in phase_momentum_scores]
    mixture_momentum_score = phase_momentum_scores[0] + phase_momentum_scores[1]
    mixture_momentum_interval = normal_mean_interval(mixture_momentum_score)
    expected_mixture_momentum = float(expected_phase_momenta.sum())
    observed_mixture_momentum = float(observed_phase_momenta.sum())
    distribution_fidelity = float(np.square(np.sqrt(observed * ideal).sum()))
    return {
        "shots": shots,
        "marginal_counts": counts.tolist(),
        "invalid_probability": float(observed[~valid].sum()),
        "total_variation_distance_vs_ideal": float(0.5 * np.abs(observed - ideal).sum()),
        "squared_bhattacharyya_fidelity_vs_ideal": distribution_fidelity,
        "decoded_phase_masses_without_postselection_renormalization": decoded.sum(axis=(0, 1)).tolist(),
        "phase_mass_abs_error_vs_classical_reference": np.abs(observed_phase_masses - expected_phase_masses).tolist(),
        "phase_mass_pointwise_95pct_wilson_intervals": phase_intervals,
        "phase_momenta_vs_classical_reference": {
            "observed": observed_phase_momenta.tolist(),
            "expected": expected_phase_momenta.tolist(),
            "absolute_error": np.abs(observed_phase_momenta - expected_phase_momenta).tolist(),
        },
        "phase_momentum_pointwise_95pct_normal_intervals": phase_momentum_intervals,
        "mixture_momentum_vs_classical_reference": {
            "observed": observed_mixture_momentum,
            "expected": expected_mixture_momentum,
            "absolute_error": abs(observed_mixture_momentum - expected_mixture_momentum),
        },
        "mixture_momentum_pointwise_95pct_normal_interval": mixture_momentum_interval,
        "momentum_interval_method": (
            "pointwise normal approximation using empirical per-shot multinomial variance; "
            "not adjusted for multiple comparisons"
        ),
        "per_basis_probability_pointwise_95pct_wilson_intervals": [
            list(wilson_interval(int(successes), shots)) for successes in counts
        ],
    }


def _write_offline_artifacts(
    output: Path,
    specs: list[dict[str, object]],
    report: dict[str, object],
    arrays: dict[str, np.ndarray],
) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "logical_circuits.json").write_text(
        json.dumps(
            {
                "execution": "offline logical circuit export; no QPU submission",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "circuits": specs,
            },
            indent=2,
        )
        + "\n"
    )
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(output / "transport_dataset.npz", **arrays)
    with (output / "validation.csv").open("w", newline="") as handle:
        fields = [
            "scenario", "steps", "phase_mass_0", "phase_mass_1", "natural_phase_1_probability",
            "balanced_phase_0_probability", "balanced_phase_1_probability", "state_preparation_gates",
            "streaming_gates", "logical_gate_count", "logical_depth_asap", "max_controls",
            "measurement_bits", "max_probability_abs_error", "max_population_abs_error", "total_variation_distance",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for spec in specs:
            masses = spec["phase_masses"]
            resource = spec["logical_resources"]
            writer.writerow(
                {
                    "scenario": spec["scenario"],
                    "steps": spec["steps"],
                    "phase_mass_0": masses[0],
                    "phase_mass_1": masses[1],
                    "natural_phase_1_probability": spec["natural_total_mass_phase_probabilities"][1],
                    "balanced_phase_0_probability": spec["phase_balanced_quantum_probabilities"][0],
                    "balanced_phase_1_probability": spec["phase_balanced_quantum_probabilities"][1],
                    "state_preparation_gates": spec["state_preparation_gates"],
                    "streaming_gates": spec["streaming_gates"],
                    "logical_gate_count": resource["logical_gate_count"],
                    "logical_depth_asap": resource["logical_depth_asap"],
                    "max_controls": resource["max_controls"],
                    "measurement_bits": spec["measurement_bits"],
                    "max_probability_abs_error": spec["max_probability_abs_error"],
                    "max_population_abs_error": spec["max_population_abs_error"],
                    "total_variation_distance": spec["total_variation_distance"],
                }
            )
    _write_vti_series(output, arrays)
    (output / "README.md").write_text(
        "# Five-qubit D1Q3 transport export\n\n"
        "These states were recorded from the local NumPy logical-gate statevector and checked against the coordinate-index classical reference. "
        "They are not noisy-simulator or physical-QPU results. The VTI files and PVD collection were generated directly from `transport_dataset.npz`; "
        "only the recorded integer time steps are present. See `validation.json` and `../../QPU_TRANSPORT.md` for assumptions and limits.\n"
    )


def _next_default_output(output: Path) -> Path:
    """Keep the default repeatable without replacing a previous result set."""
    if not output.exists() or not any(output.iterdir()):
        return output
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{time.time_ns()}"
    return output.with_name(f"{output.name}-{stamp}")


def _write_vti_series(output: Path, arrays: dict[str, np.ndarray]) -> None:
    """Export recorded four-cell states without adding or interpolating frames."""
    vti_dir = output / "vti"
    collection_path = vti_dir / "series.pvd"
    if collection_path.exists() or (vti_dir.exists() and any(vti_dir.iterdir())):
        raise FileExistsError(f"refusing to overwrite existing VTI series: {vti_dir}")
    vti_dir.mkdir(parents=True, exist_ok=True)
    populations = arrays["populations_x_v_phase"]
    names = arrays["scenario_names"].tolist()
    steps = arrays["steps"].tolist()
    collection = ET.Element("VTKFile", type="Collection", version="0.1", byte_order="LittleEndian")
    datasets = ET.SubElement(collection, "Collection")

    for scenario_index, scenario_name in enumerate(names):
        for step_index, step in enumerate(steps):
            population = populations[scenario_index, step_index]
            rho_liquid = population[:, :, 0].sum(axis=1)
            rho_gas = population[:, :, 1].sum(axis=1)
            rho_total = rho_liquid + rho_gas
            mass_fraction = np.divide(rho_liquid, rho_total, out=np.zeros_like(rho_total), where=rho_total > 0.0)
            momentum = np.einsum("xvp,v->x", population, c.C)
            ux = np.divide(momentum, rho_total, out=np.zeros_like(momentum), where=rho_total > 0.0)
            field_values = {
                "liquid_density": rho_liquid,
                "gas_density": rho_gas,
                "total_density": rho_total,
                "liquid_mass_fraction": mass_fraction,
                "ux": ux,
                "f_rest_liquid": population[:, 0, 0],
                "f_left_liquid": population[:, 1, 0],
                "f_right_liquid": population[:, 2, 0],
                "f_rest_gas": population[:, 0, 1],
                "f_left_gas": population[:, 1, 1],
                "f_right_gas": population[:, 2, 1],
            }
            root = ET.Element("VTKFile", type="ImageData", version="1.0", byte_order="LittleEndian")
            image = ET.SubElement(root, "ImageData", WholeExtent="0 3 0 0 0 0", Origin="0 0 0", Spacing="1 1 1")
            piece = ET.SubElement(image, "Piece", Extent="0 3 0 0 0 0")
            point_data = ET.SubElement(piece, "PointData", Scalars="liquid_mass_fraction", Vectors="velocity")
            ET.SubElement(piece, "CellData")
            for name, values in field_values.items():
                ET.SubElement(point_data, "DataArray", type="Float64", Name=name, format="ascii").text = " ".join(map(str, values.tolist()))
            velocity = np.column_stack((ux, np.zeros_like(ux), np.zeros_like(ux)))
            ET.SubElement(point_data, "DataArray", type="Float64", Name="velocity", NumberOfComponents="3", format="ascii").text = " ".join(map(str, velocity.ravel().tolist()))
            filename = f"{scenario_name}_step_{int(step):02d}.vti"
            ET.ElementTree(root).write(vti_dir / filename, encoding="utf-8", xml_declaration=True)
            ET.SubElement(datasets, "DataSet", timestep=str(step), group=scenario_name, part="0", file=filename)

    ET.ElementTree(collection).write(collection_path, encoding="utf-8", xml_declaration=True)


def _backend_summary(backend: object) -> dict[str, object]:
    configuration = None
    try:
        configuration = backend.configuration()
    except Exception:
        pass
    simulator = getattr(backend, "simulator", None)
    if simulator is None and configuration is not None:
        simulator = getattr(configuration, "simulator", None)
    if simulator is not False:
        raise ValueError("could not verify that the requested backend is physical")
    coupling = None
    coupling_map = getattr(backend, "coupling_map", None)
    if coupling_map is not None:
        try:
            coupling = [list(edge) for edge in coupling_map.get_edges()]
        except Exception:
            coupling = str(coupling_map)
    target = getattr(backend, "target", None)
    operations = sorted(map(str, getattr(target, "operation_names", []))) if target is not None else []
    num_qubits = getattr(backend, "num_qubits", None)
    if num_qubits is None and configuration is not None:
        num_qubits = getattr(configuration, "n_qubits", None)
    max_shots = getattr(backend, "max_shots", None)
    if max_shots is None and configuration is not None:
        max_shots = getattr(configuration, "max_shots", None)
    return {
        "name": str(getattr(backend, "name", "unknown")),
        "simulator": False,
        "num_qubits": num_qubits,
        "coupling_map_edges": coupling,
        "native_operation_names": operations,
        "max_shots": max_shots,
        "mid_circuit_measurement_required": False,
    }


def _save_calibration(backend: object, output: Path) -> dict[str, object]:
    try:
        properties = backend.properties()
        if properties is None:
            return {"status": "unavailable", "reason": "backend returned no calibration properties"}
        data = properties.to_dict()
        (output / "calibration.json").write_text(json.dumps(data, indent=2, default=str) + "\n")
        return {"status": "saved", "path": "calibration.json"}
    except Exception as error:
        return {"status": "unavailable", "reason": type(error).__name__}


def _run_backend(
    specs: list[dict[str, object]], output_root: Path, backend_name: str, submit: bool, shots: int
) -> Path:
    from qiskit import qpy
    from qiskit.quantum_info import Statevector
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    from qpu import build, metrics

    service = QiskitRuntimeService()
    backend = service.backend(backend_name)
    backend_info = _backend_summary(backend)
    if backend_info["num_qubits"] is not None and int(backend_info["num_qubits"]) < 5:
        raise ValueError("the selected physical backend has fewer than five qubits")
    if backend_info["max_shots"] is not None and shots > int(backend_info["max_shots"]):
        raise ValueError(f"requested {shots} shots exceeds backend limit {backend_info['max_shots']}")

    logical = [build(5, spec["gates"]) for spec in specs]
    for spec, circuit in zip(specs, logical, strict=True):
        state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
        np.testing.assert_allclose(state.probabilities(), spec["ideal_probability"], rtol=1e-10, atol=1e-12)
    pass_manager = generate_preset_pass_manager(backend=backend, optimization_level=2, seed_transpiler=17)
    transpiled = pass_manager.run(logical)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{time.time_ns()}"
    output = output_root / f"physical-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    with (output / "logical.qpy").open("wb") as handle:
        qpy.dump(logical, handle)
    with (output / "transpiled.qpy").open("wb") as handle:
        qpy.dump(transpiled, handle)
    circuit_records = []
    for spec, before, after in zip(specs, logical, transpiled, strict=True):
        try:
            final_layout = after.layout.final_index_layout()
        except Exception:
            final_layout = None
        circuit_records.append(
            {
                "name": spec["name"],
                "steps": spec["steps"],
                "phase_masses": spec["phase_masses"],
                "ideal_probability": spec["ideal_probability"],
                "classical_reference_probability": spec["classical_reference_probability"],
                "classical_reference_populations_x_v_phase": spec["classical_reference_populations_x_v_phase"],
                "logical_metrics": metrics(before),
                "transpiled_metrics": metrics(after),
                "layout": str(after.layout),
                "final_index_layout": final_layout,
            }
        )
    metadata: dict[str, object] = {
        "backend": backend_info,
        "shots_requested": shots,
        "optimization_level": 2,
        "seed_transpiler": 17,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "submitted_at_utc": None,
        "job_id": None,
        "execution": "transpiled for selected physical backend; not submitted",
        "calibration": _save_calibration(backend, output),
        "noisy_simulation": "not run",
        "circuits": circuit_records,
    }
    metadata_path = output / "submission.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    if submit:
        job = SamplerV2(mode=backend).run(transpiled, shots=shots)
        metadata["job_id"] = job.job_id()
        metadata["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["execution"] = "submitted to physical backend; results require explicit retrieval"
        metadata_path.write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    return metadata_path


def retrieve_job(submission_path: Path) -> Path:
    from qiskit_ibm_runtime import QiskitRuntimeService

    metadata = json.loads(submission_path.read_text())
    if not metadata.get("job_id"):
        raise ValueError("submission record has no physical job ID")
    job = QiskitRuntimeService().job(metadata["job_id"])
    result = job.result()
    reports = []
    for spec, publication in zip(metadata["circuits"], result, strict=True):
        raw_counts = publication.data.c.get_counts()
        counts = np.zeros(32, dtype=np.int64)
        for bitstring, count in raw_counts.items():
            counts[int(bitstring.replace(" ", ""), 2)] += int(count)
        reports.append(
            {
                "name": spec["name"],
                "raw_counts": {str(key): int(value) for key, value in raw_counts.items()},
                **analyze_counts(counts, spec),
            }
        )
    output = submission_path.parent / "hardware_results.json"
    output.write_text(
        json.dumps(
            {
                "execution": "physical hardware measurement",
                "backend": metadata["backend"],
                "job_id": metadata["job_id"],
                "submitted_at_utc": metadata["submitted_at_utc"],
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "results": reports,
            },
            indent=2,
        )
        + "\n"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="offline export directory or physical run parent")
    parser.add_argument("--backend", help="explicit accessible physical backend; transpiles but does not submit by itself")
    parser.add_argument("--submit", action="store_true", help="submit only with an explicit physical --backend")
    parser.add_argument("--shots", type=int, default=8192)
    parser.add_argument("--retrieve", type=Path, help="retrieve a job from a saved submission.json")
    args = parser.parse_args()
    if args.shots <= 0:
        parser.error("--shots must be positive")
    if args.submit and not args.backend:
        parser.error("--submit requires an explicit --backend")
    if args.retrieve:
        print(retrieve_job(args.retrieve))
        return

    specs, report, arrays = prepare_suite()
    output_root = args.out or DEFAULT_OUTPUT
    if args.backend:
        metadata_path = _run_backend(specs, output_root, args.backend, args.submit, args.shots)
        print(metadata_path)
        return
    if args.submit:
        parser.error("a physical backend is required for submission")
    if args.out is None:
        output_root = _next_default_output(output_root)
    _write_offline_artifacts(output_root, specs, report, arrays)
    print(json.dumps({"output": str(output_root), "status": report["status"], "cases": report["case_count"], "max_probability_error": report["max_probability_abs_error_vs_classical_reference"]}, indent=2))


if __name__ == "__main__":
    main()
