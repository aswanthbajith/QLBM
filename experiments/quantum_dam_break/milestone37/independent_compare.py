"""Compare a complete phase-source replay with saved M36 and classical trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np


GRID = (16, 16, 32)  # z, y, x
N_STEPS = 1280
SAVED_STEPS = np.arange(0, N_STEPS + 1, 64)
GEOMETRY = ("front", "floor_width", "left_height")
SCALARS = ("alpha", "rho", "mu", "pressure", "jz", "speed", "dynamic_pressure", "phi")
SHAPES = {name: (len(SAVED_STEPS), *GRID) for name in SCALARS}
SHAPES["velocity"] = (len(SAVED_STEPS), 3, *GRID)
SHAPES["wall_alpha"] = SHAPES["wall_pressure"] = (N_STEPS + 1, *GRID[:2])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_report(directory):
    report = json.loads((directory / "report.json").read_text())
    require(report["status"] == "completed", f"Incomplete run in {directory}")
    require(report["steps"] == report["configuration"]["steps"] == N_STEPS,
            f"Inconsistent horizon in {directory}")
    require(tuple(report["configuration"]["shape"]) == GRID, f"Unexpected grid in {directory}")
    return report


def verify_pair(a, b, expected_shape, label):
    require(a.shape == b.shape == expected_shape, f"Shape mismatch in {label}")
    require(np.isfinite(a).all() and np.isfinite(b).all(), f"Non-finite data in {label}")


def measure_fields(candidate, baseline):
    differences = {}
    mask_disagreements = {}
    with np.load(candidate / "fields.npz") as source, np.load(baseline / "fields.npz") as target:
        for group in (source, target):
            require(np.array_equal(group["steps"], SAVED_STEPS), "Saved-step alignment failed")
        for name, shape in SHAPES.items():
            a, b = source[name], target[name]
            verify_pair(a, b, shape, name)
            delta = a - b
            axes = tuple(range(1, a.ndim))
            differences[name] = {
                "max_abs": float(np.max(np.abs(delta))),
                "max_frame_rmse": float(np.max(np.sqrt(np.mean(delta ** 2, axis=axes)))),
            }
            if name in ("alpha", "wall_alpha"):
                mask_disagreements[name] = int(np.count_nonzero((a >= .5) != (b >= .5)))
    return differences, mask_disagreements


def measure_populations(candidate, baseline):
    differences = {}
    with np.load(candidate / "final_populations.npz") as source, np.load(baseline / "final_populations.npz") as target:
        for name, directions in (("f", 19), ("h", 7)):
            a, b = source[name], target[name]
            verify_pair(a, b, (directions, *GRID), name)
            differences[name] = float(np.max(np.abs(a - b)))
    return differences


def compare(candidate, baseline, gate_baseline):
    candidate_report = read_report(candidate)
    baseline_report = read_report(baseline)
    require(candidate_report["mode"] == "gate", "Unexpected candidate backend")
    require(baseline_report["mode"] == ("gate" if gate_baseline else "reference"), "Unexpected reference backend")
    for key in ("configuration", "SI"):
        require(candidate_report[key] == baseline_report[key], f"Mismatched {key}")

    fields, masks = measure_fields(candidate, baseline)
    populations = measure_populations(candidate, baseline)
    histories = [np.genfromtxt(p / "history.csv", delimiter=",", names=True) for p in (candidate, baseline)]
    h, ref = histories
    require(h.dtype.names == ref.dtype.names, "History columns differ")
    for history in histories:
        require(np.array_equal(history["step"], np.arange(N_STEPS + 1)), "History step sequence is incomplete")
    for name in h.dtype.names:
        verify_pair(h[name], ref[name], (N_STEPS + 1,), name)
    geometry = {name: int(np.count_nonzero(h[name] != ref[name])) for name in GEOMETRY}
    phase_drift = float(np.max(np.abs(h["phase_relative_error"])))
    material_drift = float(np.max(np.abs(h["material_relative_error"])))
    bounds = [float(h["min_alpha"].min()), float(h["max_alpha"].max())]

    # Model-scale numerical tolerances for this fixed 1,280-step replay, in lattice units.
    checks = {
        "wet_cells": masks["alpha"] == 0,
        "wall_wet_cells": masks["wall_alpha"] == 0,
        "geometry": sum(geometry.values()) == 0,
        "phase_mass": phase_drift < 1e-9,
        "material_mass": material_drift < 1e-9,
        "raw_bounds": bounds[0] >= -1e-10 and bounds[1] <= 1 + 1e-10,
        "alpha_rmse": fields["alpha"]["max_frame_rmse"] < (1e-7 if gate_baseline else 1e-6),
        "velocity": fields["velocity"]["max_abs"] < 1e-7,
        "pressure": max(fields[k]["max_abs"] for k in ("pressure", "wall_pressure")) < 1e-9,
        "populations": max(populations.values()) < 1e-7,
    }
    return {
        "steps": N_STEPS, "cells": int(np.prod(GRID)), "snapshots": len(SAVED_STEPS),
        "comparisons": fields, "geometry_disagreements": geometry,
        "wet_cell_disagreements": masks["alpha"], "wet_wall_disagreements": masks["wall_alpha"],
        "population_max_abs": populations, "phase_drift": phase_drift, "material_drift": material_drift,
        "raw_phase_min_max": bounds, "finite_fields_populations_and_history": True,
        "checks": checks, "checks_passed": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "m36", "classical", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = {
        "saved_M36": compare(args.candidate, args.m36, True),
        "fresh_classical": compare(args.candidate, args.classical, False),
    }
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for key, outcome in results.items():
        print(key, outcome["checks_passed"], outcome["comparisons"]["alpha"], outcome["geometry_disagreements"])
    return 0 if all(r["checks_passed"] for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
