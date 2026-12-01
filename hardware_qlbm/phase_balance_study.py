"""Ideal finite-shot comparison of global and phase-balanced normalization.

This is a multinomial sampling study of a fixed two-phase population profile,
not an evolving hydrodynamic model, noisy simulation, or QPU measurement.
Physical phase masses are supplied externally to both decoders.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DENSITY_RATIOS = (1.0, 10.0, 100.0, 1000.0 / 1.2)
DEFAULT_SHOTS = 8192
DEFAULT_REPLICATES = 512
DEFAULT_SEED = 20261201

# Different spatial and velocity profiles for the two phases make phase
# conditioning error measurable while keeping every valid address populated.
SPATIAL = np.array(
    ((0.40, 0.30, 0.20, 0.10), (0.10, 0.20, 0.30, 0.40)), dtype=np.float64
)
VELOCITY = np.array(
    ((0.20, 0.35, 0.45), (0.50, 0.30, 0.20)), dtype=np.float64
)


def make_profile(ratio: float) -> tuple[np.ndarray, np.ndarray]:
    masses = np.array((ratio, 1.0), dtype=np.float64)
    populations = np.empty((4, 3, 2), dtype=np.float64)
    for phase in range(2):
        populations[:, :, phase] = (
            masses[phase] * SPATIAL[phase, :, None] * VELOCITY[phase, None, :]
        )
    return populations, masses


def encode(populations: np.ndarray, masses: np.ndarray, mode: str) -> np.ndarray:
    if mode == "global":
        probability = populations / float(masses.sum())
    elif mode == "phase_balanced":
        probability = populations / (2.0 * masses[None, None, :])
    else:
        raise ValueError("mode must be 'global' or 'phase_balanced'")
    probability = np.asarray(probability, dtype=np.float64)
    if np.min(probability) < 0.0 or not np.isclose(probability.sum(), 1.0, atol=1e-14):
        raise AssertionError("encoding must be a nonnegative normalized distribution")
    return probability


def decode(counts: np.ndarray, masses: np.ndarray, mode: str, shots: int) -> np.ndarray:
    probability = counts / float(shots)
    if mode == "global":
        return probability * float(masses.sum())
    if mode == "phase_balanced":
        return probability * (2.0 * masses[None, None, :])
    raise ValueError("mode must be 'global' or 'phase_balanced'")


def wilson(successes: float, trials: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    radius = z * np.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return max(0.0, float(center - radius)), min(1.0, float(center + radius))


def simulate_case(
    ratio: float,
    mode: str,
    shots: int = DEFAULT_SHOTS,
    replicates: int = DEFAULT_REPLICATES,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    if shots <= 0 or replicates <= 0:
        raise ValueError("shots and replicates must be positive")
    populations, masses = make_profile(ratio)
    exact_probability = encode(populations, masses, mode)
    rng = np.random.default_rng(seed)
    flat_counts = rng.multinomial(shots, exact_probability.ravel(), size=replicates)
    counts = flat_counts.reshape(replicates, 4, 3, 2)
    decoded = np.stack([decode(row, masses, mode, shots) for row in counts])

    true_gas_mass = float(masses[1])
    estimated_gas_mass = decoded[:, :, :, 1].sum(axis=(1, 2))
    signed_mass_error = (estimated_gas_mass - true_gas_mass) / true_gas_mass
    gas_shots = counts[:, :, :, 1].sum(axis=(1, 2))
    true_gas_shape = populations[:, :, 1] / true_gas_mass
    gas_tvd = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        if gas_shots[index] == 0:
            gas_tvd[index] = 1.0
        else:
            observed_shape = counts[index, :, :, 1] / float(gas_shots[index])
            gas_tvd[index] = 0.5 * float(np.abs(observed_shape - true_gas_shape).sum())

    gas_probability = float(exact_probability[:, :, 1].sum())
    expected_gas_shots = shots * gas_probability
    observed_pooled_gas_count = int(gas_shots.sum())
    pooled_trial_count = shots * replicates
    gas_mass_estimator_sigma = (
        float(np.sqrt(ratio / shots)) if mode == "global" else float(1.0 / np.sqrt(shots))
    )
    return {
        "ratio": ratio,
        "mode": mode,
        "shots": shots,
        "replicates": replicates,
        "seed": seed,
        "exact_gas_phase_probability": gas_probability,
        "expected_gas_shots": expected_gas_shots,
        "observed_pooled_gas_count_probability": observed_pooled_gas_count / pooled_trial_count,
        "observed_pooled_gas_count_probability_95pct_wilson": list(
            wilson(observed_pooled_gas_count, pooled_trial_count)
        ),
        "observed_gas_shots_mean": float(np.mean(gas_shots)),
        "observed_gas_shots_std": float(np.std(gas_shots, ddof=1)) if replicates > 1 else 0.0,
        "gas_mass_relative_signed_error_mean": float(np.mean(signed_mass_error)),
        "gas_mass_relative_error_mean_abs": float(np.mean(np.abs(signed_mass_error))),
        "gas_mass_relative_error_abs_p95": float(np.quantile(np.abs(signed_mass_error), 0.95)),
        "gas_mass_relative_error_theoretical_sigma": gas_mass_estimator_sigma,
        "gas_conditional_shape_tvd_mean": float(np.mean(gas_tvd)),
        "gas_conditional_shape_tvd_p95": float(np.quantile(gas_tvd, 0.95)),
        "phase_mass_is_rescaled_after_measurement": False,
        "uses_known_phase_mass_for_decode": True,
        "raw_counts": counts,
        "decoded_populations": decoded,
        "signed_relative_mass_errors": signed_mass_error,
        "gas_shots": gas_shots,
        "gas_shape_tvd": gas_tvd,
    }


def run_study(
    output: Path,
    shots: int = DEFAULT_SHOTS,
    replicates: int = DEFAULT_REPLICATES,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output path: {output}")
    records = []
    raw_counts = []
    decoded_populations = []
    signed_errors = []
    gas_shots = []
    shape_tvd = []
    ratio_labels = []
    mode_labels = []
    seed_labels = []
    for ratio_index, ratio in enumerate(DENSITY_RATIOS):
        for mode_index, mode in enumerate(("global", "phase_balanced")):
            case_seed = seed + ratio_index * 10000 + mode_index * 1000
            case = simulate_case(ratio, mode, shots, replicates, case_seed)
            records.append({key: value for key, value in case.items() if not isinstance(value, np.ndarray)})
            raw_counts.append(case["raw_counts"])
            decoded_populations.append(case["decoded_populations"])
            signed_errors.append(case["signed_relative_mass_errors"])
            gas_shots.append(case["gas_shots"])
            shape_tvd.append(case["gas_shape_tvd"])
            ratio_labels.append(ratio)
            mode_labels.append(mode)
            seed_labels.append(case_seed)

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "phase_balance_counts.npz",
        raw_counts=np.asarray(raw_counts, dtype=np.int64),
        decoded_populations=np.asarray(decoded_populations, dtype=np.float64),
        signed_relative_gas_mass_errors=np.asarray(signed_errors, dtype=np.float64),
        gas_phase_shots=np.asarray(gas_shots, dtype=np.int64),
        gas_shape_tvd=np.asarray(shape_tvd, dtype=np.float64),
        density_ratio=np.asarray(ratio_labels, dtype=np.float64),
        encoding_mode=np.asarray(mode_labels, dtype="U16"),
        seed=np.asarray(seed_labels, dtype=np.int64),
        spatial_profile=SPATIAL,
        velocity_profile=VELOCITY,
    )
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Numerically validated ideal multinomial sampling comparison",
        "execution": "NumPy ideal multinomial draws only; no gate noise, noisy simulator, or physical QPU",
        "model_scope": "Fixed unequal spatial phase profiles for measurement-noise analysis only; no time evolution, interface force, or hydrodynamic claim",
        "normalizations": {
            "global": "P[x,v,p]=f[x,v,p]/(M_liquid+M_gas); decode by the known total physical mass",
            "phase_balanced": "P[x,v,p]=f[x,v,p]/(2*M_p); decode phase p by its known physical mass 2*M_p",
            "post_measurement_phase_mass_rescaling": False,
            "interpretation": "Balanced encoding gives half the samples to each phase, but absolute mass reconstruction still depends on known phase masses. Global normalization gives the rare gas phase probability 1/(ratio+1).",
        },
        "sampling": {
            "density_ratios_liquid_to_gas": list(DENSITY_RATIOS),
            "shots_per_circuit": shots,
            "independent_replicates_per_ratio_and_encoding": replicates,
            "seed_base": seed,
            "seed_schedule": "seed_base + ratio_index*10000 + encoding_index*1000",
            "confidence_interval": "95% Wilson interval from observed gas counts pooled over independent replicate circuits, reported separately per ratio and encoding",
            "gas_shape_tvd": "conditional within-phase gas profile TVD; separately reports raw gas mass error and does not imply free postselection",
            "cases": records,
            "raw_arrays": "phase_balance_counts.npz",
        },
        "limitations": [
            "The source profiles are prescribed and are not an interface or a dam-break solution.",
            "The simulation is ideal multinomial sampling; it excludes gate/readout error and backend drift.",
            "Phase-balanced reconstruction requires externally supplied phase masses; it does not estimate those masses from an initially unknown mixture.",
        ],
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Phase-normalization shot study\n\n"
        "`phase_balance_counts.npz` preserves all multinomial counts, decoded estimates, and per-replicate gas errors. The experiment compares global and phase-balanced normalization for fixed prescribed profiles at four density ratios. It is not a fluid evolution or hardware measurement. See `validation.json` for seeds, formulas, intervals, and limits.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new output directory; an existing path is never overwritten")
    parser.add_argument("--shots", type=int, default=DEFAULT_SHOTS)
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("phase-balance-%Y%m%dT%H%M%SZ")
    output = args.out or ROOT / "increment_results" / "phase_balance" / stamp
    report = run_study(output, args.shots, args.replicates, args.seed)
    print(json.dumps({
        "output": str(output),
        "ratios": report["sampling"]["density_ratios_liquid_to_gas"],
        "shots": args.shots,
        "replicates": args.replicates,
        "cases": [{
            "ratio": case["ratio"],
            "mode": case["mode"],
            "expected_gas_shots": case["expected_gas_shots"],
            "mean_abs_gas_mass_relative_error": case["gas_mass_relative_error_mean_abs"],
            "p95_abs_gas_mass_relative_error": case["gas_mass_relative_error_abs_p95"],
            "mean_conditional_gas_shape_tvd": case["gas_conditional_shape_tvd_mean"],
        } for case in report["sampling"]["cases"]],
    }, indent=2))


if __name__ == "__main__":
    main()
