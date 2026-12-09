"""Compare fresh OpenLB CSV and Qiskit Aer snapshots in lattice units."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

NX, NY, STEPS = 48, 24, 800
SHARED_STEPS = np.arange(0, STEPS + 1, 10, dtype=np.int64)
OPENLB_STEPS = np.asarray([0, 1, 2, *range(10, STEPS + 1, 10)], dtype=np.int64)
OPENLB_COLUMNS = (
    "step", "x", "y", "liquid_fraction", "density", "pressure",
    "ux", "uy", "ax", "ay",
)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one raw output file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def front(liquid_fraction: np.ndarray) -> np.ndarray:
    """Return the rightmost one-based wet column in the bottom three rows."""
    wet = np.any(liquid_fraction[:, :3, :] > 0.5, axis=1)
    columns = np.arange(1, NX + 1, dtype=np.int64)
    return np.max(np.where(wet, columns, 0), axis=1)


def _read_aer(aer_dir: Path) -> tuple[dict, np.ndarray, np.ndarray, list[dict]]:
    report = json.loads((aer_dir / "report.json").read_text(encoding="utf-8"))
    expected = {
        "grid_xy": [NX, NY],
        "mode": "aer",
        "steps_completed": STEPS,
        "gravity_lattice_units": 0.00055,
        "initial_phase_amplitude": 0.68,
        "aer_circuit_executions": STEPS,
        "wall": "closed free-slip specular reflection",
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"Aer {key}: {report.get(key)!r}; expected {value!r}")
    execution = report.get("execution", "").lower()
    if "qiskit aer cpu statevector circuit" not in execution:
        raise ValueError("Aer report does not identify Aer statevector execution")
    if "numpy streaming" in execution:
        raise ValueError("Aer report describes a NumPy streaming fallback")

    with np.load(aer_dir / "liquid_fraction.npz", allow_pickle=False) as archive:
        phase = np.asarray(archive["liquid_fraction"], dtype=np.float64)
        steps = np.asarray(archive["step"], dtype=np.int64)
    if phase.shape != (len(SHARED_STEPS), NY, NX):
        raise ValueError(f"Aer phase field shape is {phase.shape}, expected (81, 24, 48)")
    if not np.array_equal(steps, SHARED_STEPS):
        raise ValueError("Aer snapshots must be exactly steps 0, 10, ..., 800")
    if not np.isfinite(phase).all():
        raise ValueError("Aer liquid-fraction output contains nonfinite values")

    with (aer_dir / "aer_streaming_steps.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        audit = list(csv.DictReader(stream))
    if len(audit) != STEPS:
        raise ValueError(f"Aer circuit audit has {len(audit)} rows, expected 800")
    audited_steps = np.asarray([int(row["step"]) for row in audit], dtype=np.int64)
    auxiliary = np.asarray(
        [float(row["auxiliary_probability"]) for row in audit], dtype=np.float64
    )
    if not np.array_equal(audited_steps, np.arange(1, STEPS + 1)):
        raise ValueError("Aer audit must contain one ordered entry per timestep")
    if not np.isfinite(auxiliary).all() or np.max(auxiliary) > 1e-14:
        raise ValueError("Aer auxiliary qubit did not return to zero within tolerance")
    return report, phase, steps, audit


def _read_openlb(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as stream:
        header = next(csv.reader(stream), None)
    if tuple(header or ()) != OPENLB_COLUMNS:
        raise ValueError(f"Unexpected OpenLB CSV columns: {header!r}")
    values = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    expected_count = len(OPENLB_STEPS) * NX * NY
    if values.shape != (expected_count, len(OPENLB_COLUMNS)):
        raise ValueError(
            f"OpenLB CSV has shape {values.shape}, expected "
            f"({expected_count}, {len(OPENLB_COLUMNS)})"
        )
    if not np.isfinite(values).all():
        raise ValueError("OpenLB output contains nonfinite values")
    keys = values[:, :3]
    if not np.array_equal(keys, np.rint(keys)):
        raise ValueError("OpenLB timestep and coordinates must be integer-valued")
    expected_keys = np.asarray(
        [
            (step, x, y)
            for step in OPENLB_STEPS
            for y in range(NY)
            for x in range(NX)
        ],
        dtype=np.int64,
    )
    order = np.lexsort((keys[:, 1], keys[:, 2], keys[:, 0]))
    if not np.array_equal(keys[order].astype(np.int64), expected_keys):
        raise ValueError("OpenLB output has missing, duplicated, or unexpected cells")
    return values[order].reshape(len(OPENLB_STEPS), NY, NX, len(OPENLB_COLUMNS))


def _metrics(
    openlb_path: Path,
    aer_dir: Path,
    report: dict,
    aer_phase: np.ndarray,
    aer_steps: np.ndarray,
    audit: list[dict],
    openlb: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    shared = openlb[np.searchsorted(OPENLB_STEPS, aer_steps)]
    openlb_phase = shared[..., 3]
    density = shared[..., 4]
    initial_error = float(np.max(np.abs(aer_phase[0] - openlb_phase[0])))
    initial_speed = float(np.max(np.hypot(shared[0, ..., 6], shared[0, ..., 7])))
    density_error = float(
        np.max(np.abs(density - (0.25 + 0.75 * openlb_phase)))
    )
    if max(initial_error, initial_speed, density_error) > 1e-12:
        raise ValueError(
            "Initial contract failed at absolute tolerance 1e-12: "
            f"phase={initial_error:.17g}, speed={initial_speed:.17g}, "
            f"density={density_error:.17g}"
        )

    aer_front, openlb_front = front(aer_phase), front(openlb_phase)
    rmse = np.sqrt(np.mean((aer_phase - openlb_phase) ** 2, axis=(1, 2)))
    aer_mass = aer_phase.sum(axis=(1, 2))
    openlb_mass = openlb_phase.sum(axis=(1, 2))
    final_openlb = openlb_phase[-1]
    auxiliary = [float(row["auxiliary_probability"]) for row in audit]
    reference_checks = {
        "aer_final_front_is_34": bool(aer_front[-1] == 34),
        "openlb_final_front_is_33": bool(openlb_front[-1] == 33),
        "maximum_front_gap_is_one": bool(np.max(np.abs(aer_front - openlb_front)) == 1),
        "final_rmse_near_0.03023": bool(abs(float(rmse[-1]) - 0.03023) <= 5e-5),
    }
    result = {
        "shared_snapshots": int(len(aer_steps)),
        "openlb_snapshots": int(len(OPENLB_STEPS)),
        "aer_circuit_executions": int(report["aer_circuit_executions"]),
        "aer_auxiliary_probability_max": float(max(auxiliary)),
        "initial_liquid_fraction_max_abs_error": initial_error,
        "initial_openlb_max_speed": initial_speed,
        "openlb_density_mixing_max_abs_error": density_error,
        "aer_front_initial_final": [int(aer_front[0]), int(aer_front[-1])],
        "openlb_front_initial_final": [int(openlb_front[0]), int(openlb_front[-1])],
        "maximum_front_gap_cells": int(np.max(np.abs(aer_front - openlb_front))),
        "final_liquid_fraction_rmse": float(rmse[-1]),
        "final_openlb_phase_minimum": float(final_openlb.min()),
        "final_openlb_phase_maximum": float(final_openlb.max()),
        "final_openlb_overshoot_above_one": float(max(0.0, final_openlb.max() - 1.0)),
        "final_openlb_cells_above_one": int(np.sum(final_openlb > 1.0)),
        "final_aer_phase_sum_drift": float(aer_mass[-1] - aer_mass[0]),
        "maximum_saved_aer_phase_sum_drift": float(np.max(np.abs(aer_mass - aer_mass[0]))),
        "final_openlb_phase_sum_drift": float(openlb_mass[-1] - openlb_mass[0]),
        "maximum_saved_openlb_phase_sum_drift": float(
            np.max(np.abs(openlb_mass - openlb_mass[0]))
        ),
        "reference_checks": reference_checks,
        "openlb_csv_sha256": sha256(openlb_path),
        "aer_phase_npz_sha256": sha256(aer_dir / "liquid_fraction.npz"),
    }
    return result, shared, aer_front, openlb_front


def compare(openlb_path: Path, aer_dir: Path) -> dict:
    """Validate complete outputs and return metrics without altering either field."""
    report, aer_phase, aer_steps, audit = _read_aer(aer_dir)
    openlb = _read_openlb(openlb_path)
    result, _, _, _ = _metrics(
        openlb_path, aer_dir, report, aer_phase, aer_steps, audit, openlb
    )
    return result


def main(argv: list[str] | None = None) -> None:
    """Validate fresh simulation outputs and write CSV/JSON metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("openlb_csv", type=Path, help="fresh matched OpenLB fields CSV")
    parser.add_argument("aer_dir", type=Path, help="fresh Aer output directory")
    parser.add_argument("output_dir", type=Path, help="new comparison output directory")
    args = parser.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"output directory is not empty: {args.output_dir}")

    report, aer_phase, steps, audit = _read_aer(args.aer_dir)
    openlb = _read_openlb(args.openlb_csv)
    metrics, shared, aer_front, openlb_front = _metrics(
        args.openlb_csv, args.aer_dir, report, aer_phase, steps, audit, openlb
    )
    openlb_phase = shared[..., 3]
    rmse = np.sqrt(np.mean((aer_phase - openlb_phase) ** 2, axis=(1, 2)))
    aer_mass = aer_phase.sum(axis=(1, 2))
    openlb_mass = openlb_phase.sum(axis=(1, 2))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "step", "aer_front", "openlb_front", "openlb_minus_aer_front",
                "phase_rmse", "aer_phase_sum_drift", "openlb_phase_sum_drift",
            ]
        )
        writer.writerows(
            zip(
                steps, aer_front, openlb_front, openlb_front - aer_front, rmse,
                aer_mass - aer_mass[0], openlb_mass - openlb_mass[0], strict=True,
            )
        )
    (args.output_dir / "comparison.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
