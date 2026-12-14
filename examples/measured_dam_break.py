"""Run the matched 800-step tank with gate preparation and sampled feedback."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import numpy as np
import qiskit

from examples.two_phase_dam_break import initial_tank, front, save_gif
from qlbm.multiphase_hybrid.measured_feedback import MeasuredStreamer
from qlbm.multiphase_hybrid import model


def run(output, shots, seed):
    tank, state = initial_tank(0.00055, 0.68)
    reference = state
    engine = MeasuredStreamer(shots, seed)
    frames, fields, metrics = [], [], []
    initial_volume = (state.phase.sum() + 48 * 24) / 2
    for t in range(801):
        if t:
            state = engine.advance(tank, state)
            reference = tank.step(reference)
        phi, velocity = tank.fields(state)
        liquid = (phi + 1) / 2
        expected = (reference.phase.sum(axis=-1) + 1) / 2
        mach = float(np.max(np.linalg.norm(velocity, axis=-1)) / np.sqrt(model.CS2))
        if not np.isfinite(mach) or mach > tank.params.max_mach:
            raise ArithmeticError(f"Mach limit at step {t}: {mach}")
        metrics.append(dict(step=t, front_cell=front(phi), reference_front=front(2*expected-1),
                            volume_drift=float(liquid.sum()-initial_volume), mach=mach,
                            fraction_rmse=float(np.sqrt(np.mean((liquid-expected)**2))),
                            max_flow_error=float(np.max(abs(state.flow-reference.flow))),
                            max_phase_error=float(np.max(abs(state.phase-reference.phase)))))
        if t % 10 == 0:
            frames.append(t)
            fields.append(liquid.copy())
        if t % 100 == 0:
            print(t, metrics[-1], flush=True)

    if [r.step for r in engine.steps] != list(range(1, 801)):
        raise ArithmeticError("Incomplete measured feedback history")
    for filename, rows in [("history.csv", metrics),
                           ("readout.csv", [asdict(r) for r in engine.steps])]:
        with (output / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(output / "liquid_fraction.npz", step=frames, liquid_fraction=fields)
    save_gif(output / "tank_dam_break.gif", frames, fields, label="Ideal sampled feedback")
    report = dict(backend="CPU ideal rotation-tree shot simulator, Qiskit circuits",
                  qiskit=qiskit.__version__, numpy=np.__version__, seed=seed, shots_per_step=shots,
                  grid_xy=[48, 24], steps=800, gravity=0.00055, phase_amplitude=0.68,
                  qubits=19, final=metrics[-1], max_abs_volume_drift=max(abs(m["volume_drift"]) for m in metrics),
                  worst_fraction_rmse=max(m["fraction_rmse"] for m in metrics),
                  peak_mach=max(m["mach"] for m in metrics),
                  peak_raw_phase_drift=max(abs(r.raw_phase_drift) for r in engine.steps))
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("qlbm-output/measured-feedback"))
    parser.add_argument("--shots", type=int, default=10**14)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        run(Path(temp), args.shots, args.seed)
        Path(temp).rename(args.output)


if __name__ == "__main__":
    main()
