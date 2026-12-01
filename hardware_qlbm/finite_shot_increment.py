"""Finite-shot feedback study for the adaptive 7-qubit D1Q3 collision circuit.

This is an ideal multinomial sampler around the exact NumPy gate simulator.
It includes no device noise, calibration, queue, or physical QPU measurement.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import collision_increment as c
import experiment as e

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "increment_results"
SYSTEM_STATES = 32
JOINT_STATES = 128
SHOTS_PER_PHASE_EXPECTED = 0.5
VALID_SYSTEM = np.array([((i >> 1) & 3) != 3 for i in range(SYSTEM_STATES)])


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided Wilson score interval for a measured phase probability."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Wilson inputs require 0 <= successes <= trials and trials > 0")
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    radius = z * np.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return max(0.0, float(center - radius)), min(1.0, float(center + radius))


def total_momentum(populations: np.ndarray) -> float:
    return float(np.einsum("xvp,v->", populations, c.C))


def max_velocity_error(populations: np.ndarray, reference: np.ndarray) -> float:
    mass = populations.sum(axis=(1, 2))
    reference_mass = reference.sum(axis=(1, 2))
    momentum = np.einsum("xvp,v->x", populations, c.C)
    reference_momentum = np.einsum("xvp,v->x", reference, c.C)
    velocity = np.divide(momentum, mass, out=np.zeros_like(momentum), where=mass > 0.0)
    reference_velocity = np.divide(
        reference_momentum,
        reference_mass,
        out=np.zeros_like(reference_momentum),
        where=reference_mass > 0.0,
    )
    return float(np.max(np.abs(velocity - reference_velocity)))


def exact_joint_probabilities(
    populations: np.ndarray,
    omega: tuple[float, float],
    coupled: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 7-qubit joint probabilities, ideal 5-qubit marginal, and masses."""
    source = c.flat1(populations)
    target = c.flat1(c.bgk1(populations, omega, coupled))
    prep, collision, stream, phase_masses = c.circuit(
        source,
        target,
        5,
        (1, 2),
        c.groups1(),
        e.periodic(),
        balanced=True,
    )
    state = e.init_state(7, prep + collision + stream)
    joint = np.abs(state) ** 2
    if joint.shape != (JOINT_STATES,):
        raise AssertionError(f"expected 7-qubit state, got {joint.shape}")
    marginal = joint.reshape(4, SYSTEM_STATES).sum(axis=0)
    expected = e.encode(e.reference1(target), balanced=True)
    np.testing.assert_allclose(marginal, expected, rtol=2e-12, atol=2e-14)
    return joint, marginal, phase_masses


def decode_counts(
    system_counts: np.ndarray,
    shots: int,
    normalization_masses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Decode raw counts without postselection renormalization."""
    counts = np.asarray(system_counts, dtype=np.int64)
    masses = np.asarray(normalization_masses, dtype=np.float64)
    if counts.shape != (SYSTEM_STATES,) or masses.shape != (2,):
        raise ValueError("invalid system count or phase-mass shape")
    probabilities = counts / float(shots)
    invalid_probability = float(probabilities[~VALID_SYSTEM].sum())
    decoded = e.decode(probabilities * VALID_SYSTEM, masses, balanced=True)
    phase_counts = np.array(
        [counts[(np.arange(SYSTEM_STATES) % 2 == phase) & VALID_SYSTEM].sum() for phase in (0, 1)],
        dtype=np.int64,
    )
    return c.unflat1(decoded), phase_counts, int(counts.sum()), invalid_probability


def reference_history(
    initial: np.ndarray,
    omega: tuple[float, float],
    coupled: bool,
    steps: int,
) -> np.ndarray:
    """Advance the independent scalar BGK reference and exact periodic streaming."""
    history = [initial.copy()]
    state = initial.copy()
    for _ in range(steps):
        post = c.bgk1_reference(state, omega, coupled)
        state = np.stack(
            [np.roll(post[:, v, :], int(c.C[v]), axis=0) for v in range(3)],
            axis=1,
        )
        history.append(state.copy())
    return np.asarray(history)


def one_feedback_run(
    initial: np.ndarray,
    reference: np.ndarray,
    *,
    shots: int,
    seed: int,
    omega: tuple[float, float],
    coupled: bool,
    mode: str,
) -> dict[str, np.ndarray]:
    """Run one adaptive trajectory with raw or mass-constrained reconstruction.

    `raw_scale` feeds back populations decoded with the current phase-mass
    estimates. `phase_constrained` keeps the known initial phase masses and
    records the post-measurement scaling applied to each phase. Both paths save
    the uncorrected reconstructed populations.
    """
    if mode not in {"raw_scale", "phase_constrained"}:
        raise ValueError("mode must be raw_scale or phase_constrained")
    rng = np.random.default_rng(seed)
    target_masses = initial.sum(axis=(0, 1))
    populations = initial.copy()
    used_history = [populations.copy()]
    raw_history = []
    phase_counts_history = []
    phase_mass_intervals = []
    tvd_history = []
    invalid_history = []
    correction_l1_history = []
    correction_factors_history = []
    diagnostics = []

    for step in range(reference.shape[0] - 1):
        joint, ideal_system, input_masses = exact_joint_probabilities(populations, omega, coupled)
        joint_counts = rng.multinomial(shots, joint)
        system_counts = joint_counts.reshape(4, SYSTEM_STATES).sum(axis=0)
        sampled_system = system_counts / float(shots)
        decode_masses = input_masses if mode == "raw_scale" else target_masses
        raw, phase_counts, decoded_shots, invalid_probability = decode_counts(
            system_counts, shots, decode_masses
        )
        if decoded_shots != shots:
            raise AssertionError("system marginal did not account for every shot")

        measured_phase_masses = raw.sum(axis=(0, 1))
        correction_factors = np.ones(2, dtype=np.float64)
        used = raw.copy()
        if mode == "phase_constrained":
            if np.any(measured_phase_masses <= 0.0):
                raise RuntimeError("a phase received zero valid counts; constrained feedback is undefined")
            correction_factors = target_masses / measured_phase_masses
            used *= correction_factors[None, None, :]

        raw_history.append(raw.copy())
        used_history.append(used.copy())
        phase_counts_history.append(phase_counts)
        phase_mass_intervals.append(
            [
                (2.0 * decode_masses[p] * np.asarray(wilson_interval(int(phase_counts[p]), shots))).tolist()
                for p in (0, 1)
            ]
        )
        tvd_history.append(float(0.5 * np.abs(sampled_system - ideal_system).sum()))
        invalid_history.append(invalid_probability)
        correction_l1_history.append(float(np.abs(used - raw).sum()))
        correction_factors_history.append(correction_factors)

        ref = reference[step + 1]
        diagnostics.append(
            [
                float(np.max(np.abs(used - ref))),
                float(np.max(np.abs(used.sum(axis=(0, 1)) - target_masses))),
                float(abs(total_momentum(used) - total_momentum(ref))),
                max_velocity_error(used, ref),
                float(np.min(used)),
            ]
        )
        populations = used

    return {
        "used_populations": np.asarray(used_history),
        "raw_populations": np.asarray(raw_history),
        "phase_counts": np.asarray(phase_counts_history),
        "phase_mass_95pct_intervals": np.asarray(phase_mass_intervals, dtype=np.float64),
        "total_variation_distance": np.asarray(tvd_history),
        "invalid_probability": np.asarray(invalid_history),
        "correction_l1": np.asarray(correction_l1_history),
        "correction_factors": np.asarray(correction_factors_history),
        "diagnostics": np.asarray(diagnostics),
    }


def summarize(values: np.ndarray) -> dict[str, list[float]]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": np.mean(values, axis=0).tolist(),
        "median": np.median(values, axis=0).tolist(),
        "p05": np.quantile(values, 0.05, axis=0).tolist(),
        "p95": np.quantile(values, 0.95, axis=0).tolist(),
    }


def run(
    shots: int = 8192,
    repeats: int = 32,
    steps: int = 8,
    seed: int = 20261201,
    density_ratio: float = 10.0,
    omega: tuple[float, float] = (0.7, 0.9),
    output_stem: str = "finite_shot_feedback",
) -> dict[str, object]:
    if shots <= 0 or repeats <= 0 or steps <= 0:
        raise ValueError("shots, repeats, and steps must be positive")
    if density_ratio <= 0.0:
        raise ValueError("density_ratio must be positive")
    if not output_stem or Path(output_stem).name != output_stem:
        raise ValueError("output_stem must be a non-empty filename stem")

    initial = c.example(seed=8, ratio=density_ratio)
    reference = reference_history(initial, omega, True, steps)
    runs: dict[str, list[dict[str, np.ndarray]]] = {"raw_scale": [], "phase_constrained": []}
    for replicate in range(repeats):
        for mode_index, mode in enumerate(runs):
            runs[mode].append(
                one_feedback_run(
                    initial,
                    reference,
                    shots=shots,
                    seed=seed + replicate * 1009 + mode_index * 100003,
                    omega=omega,
                    coupled=True,
                    mode=mode,
                )
            )

    diagnostics_names = [
        "max_population_abs_error",
        "max_phase_mass_abs_error",
        "mixture_momentum_abs_error",
        "max_cell_velocity_abs_error",
        "minimum_population",
    ]
    summary: dict[str, object] = {
        "execution": "finite-shot ideal sampler over exact NumPy gate-statevector probabilities; no device noise, no QPU",
        "source_model": "recovered coupled D1Q3 adaptive BGK collision dilation with periodic streaming",
        "seed": seed,
        "density_ratio": density_ratio,
        "phase_masses_initial": initial.sum(axis=(0, 1)).tolist(),
        "shots_per_timestep": shots,
        "independent_replicates": repeats,
        "timesteps": steps,
        "omega": list(omega),
        "reference_execution": "independent scalar BGK formula plus exact periodic permutation",
        "phase_constrained_reconstruction": "raw phase counts retained; per-phase scale correction to known initial masses applied before the next feedback step",
        "metrics": {},
    }
    arrays: dict[str, np.ndarray] = {
        "reference_populations": reference,
        "initial_populations": initial,
    }
    for mode, trajectories in runs.items():
        diagnostics = np.stack([t["diagnostics"] for t in trajectories])
        tvd = np.stack([t["total_variation_distance"] for t in trajectories])
        correction = np.stack([t["correction_l1"] for t in trajectories])
        phase_counts = np.stack([t["phase_counts"] for t in trajectories])
        summary["metrics"][mode] = {
            "diagnostics_by_timestep": {
                name: summarize(diagnostics[:, :, index])
                for index, name in enumerate(diagnostics_names)
            },
            "tvd_vs_ideal_marginal": summarize(tvd),
            "phase_sample_counts": summarize(phase_counts),
            "l1_population_correction": summarize(correction),
            "max_invalid_probability": float(
                max(np.max(t["invalid_probability"]) for t in trajectories)
            ),
            "raw_phase_mass_measurements": np.stack(
                [t["raw_populations"].sum(axis=(1, 2)) for t in trajectories]
            ).tolist(),
        }
        arrays[f"{mode}_used_populations"] = np.stack([t["used_populations"] for t in trajectories])
        arrays[f"{mode}_raw_populations"] = np.stack([t["raw_populations"] for t in trajectories])
        arrays[f"{mode}_phase_counts"] = phase_counts
        arrays[f"{mode}_phase_mass_95pct_intervals"] = np.stack(
            [t["phase_mass_95pct_intervals"] for t in trajectories]
        )
        arrays[f"{mode}_tvd"] = tvd
        arrays[f"{mode}_correction_l1"] = correction
        arrays[f"{mode}_correction_factors"] = np.stack(
            [t["correction_factors"] for t in trajectories]
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT / f"{output_stem}.npz", **arrays)
    (OUTPUT / f"{output_stem}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--density-ratio", type=float, default=10.0)
    parser.add_argument("--output-stem", default="finite_shot_feedback")
    args = parser.parse_args()
    run(args.shots, args.repeats, args.steps, args.seed, args.density_ratio, output_stem=args.output_stem)
