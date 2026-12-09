"""Audit all Aer flow and phase populations against an independent streaming path."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from examples.two_phase_dam_break import front, initial_tank
from qlbm.multiphase_hybrid.aer_wall_streaming import AerWallStreamer


def audit(steps: int = 800, threads: int = 2, tolerance: float = 2e-13, *, progress: bool = False):
    if steps < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("steps and tolerance must be positive")
    tank, actual = initial_tank(0.00055, 0.68)
    reference_tank, reference = initial_tank(0.00055, 0.68)
    streamer = AerWallStreamer(threads=threads)
    rows = []
    initial_front = front(actual.phase.sum(axis=-1))
    for step in range(1, steps + 1):
        # The reference never supplies data to Aer. Both trajectories evolve independently.
        actual = streamer.advance(tank, actual)
        reference = reference_tank.step(reference)
        if actual.step != step or reference.step != step or streamer.steps[-1].step != step:
            raise RuntimeError(f"timestep mismatch at step {step}")
        flow_error = float(np.max(np.abs(actual.flow - reference.flow)))
        phase_error = float(np.max(np.abs(actual.phase - reference.phase)))
        phase_actual = actual.phase.sum(axis=-1)
        phase_reference = reference.phase.sum(axis=-1)
        fraction_error = 0.5 * float(np.max(np.abs(phase_actual - phase_reference)))
        if not np.all(np.isfinite([flow_error, phase_error, fraction_error])):
            raise ArithmeticError(f"nonfinite comparison at step {step}")
        if max(flow_error, phase_error, fraction_error) > tolerance:
            raise ArithmeticError(
                f"mismatch at step {step}: flow={flow_error:.3g}, "
                f"phase={phase_error:.3g}, liquid fraction={fraction_error:.3g}"
            )
        rows.append(dict(step=step, flow_population_max_abs=flow_error,
                         phase_population_max_abs=phase_error,
                         liquid_fraction_max_abs=fraction_error,
                         aer_front=front(phase_actual), classical_front=front(phase_reference),
                         auxiliary_probability=streamer.steps[-1].auxiliary_probability))
        if progress and (step % 100 == 0 or step == steps):
            print(f"Audited {step}/{steps} timesteps", flush=True)
    if len(streamer.steps) != steps:
        raise RuntimeError("expected one successful Aer execution per timestep")
    report = dict(grid_xy=[48, 24], steps=steps, aer_executions=len(streamer.steps),
                  population_shape_yxq=list(actual.flow.shape), tolerance=tolerance,
                  aer_front=[initial_front, rows[-1]["aer_front"]],
                  maximum_front_gap=max(abs(r["aer_front"] - r["classical_front"]) for r in rows),
                  reference="Independent NumPy mirrored-wall streaming; shared physical model and collision")
    for field in ("flow_population_max_abs", "phase_population_max_abs",
                  "liquid_fraction_max_abs", "auxiliary_probability"):
        record = max(rows, key=lambda row: row[field])
        report[field] = dict(value=record[field], step=record["step"])
    return rows, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("aer_population_audit"))
    args = parser.parse_args()
    rows, report = audit(args.steps, args.threads, progress=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "population_errors.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
