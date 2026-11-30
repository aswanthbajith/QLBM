"""Reproduce the hybrid M37 solver on the frozen reduced validation case."""

from dataclasses import asdict, replace
import argparse
import json
from pathlib import Path
import time

import numpy as np

from milestone27.solver import ThreeDDamBreak
from milestone38.dam_break import geometry, initial_conditions
from milestone37.run import ConnectedDamBreak
from qlbm.multiphase import Physics


def run(shape=(4, 8, 16), steps=128, k=40, output=None):
    """Compare M37's gate-backed hybrid path with the classical solver."""
    shape = tuple(shape)
    config = replace(
        Physics.primary_validation(),
        # M31's signed division kernel is calibrated for viscosity below 2^-17.
        nu_liquid=2.682408846068862e-6,
    )
    populations, _, _ = initial_conditions(shape, config)
    phase_initial = populations[19:].sum(axis=0)
    background = np.broadcast_to(
        phase_initial.mean((1, 2), keepdims=True), shape
    )

    hybrid = ConnectedDamBreak(shape=shape, **asdict(config), k=k)
    classical = ThreeDDamBreak(shape=shape, **asdict(config))
    hybrid.set_hydrostatic_background(background)
    classical.set_hydrostatic_background(background)

    f_hybrid, h_hybrid = populations[:19].copy(), populations[19:].copy()
    f_classical, h_classical = f_hybrid.copy(), h_hybrid.copy()
    initial_mass = float(h_hybrid.sum())
    initial_geometry = geometry(phase_initial)
    max_population_difference = 0.0
    max_mass_drift = 0.0
    phase_min, phase_max = float(phase_initial.min()), float(phase_initial.max())

    started = time.perf_counter()
    for _ in range(steps):
        f_hybrid, h_hybrid = hybrid.step(f_hybrid, h_hybrid, "gate")
        f_classical, h_classical = classical.step(
            f_classical, h_classical, "reference"
        )
        if not all(
            np.isfinite(field).all()
            for field in (f_hybrid, h_hybrid, f_classical, h_classical)
        ):
            raise FloatingPointError("non-finite population during evolution")

        alpha = h_hybrid.sum(axis=0)
        if alpha.min() < -1e-10 or alpha.max() > 1 + 1e-10:
            raise ValueError("hybrid phase fraction left [0, 1]")
        phase_min = min(phase_min, float(alpha.min()))
        phase_max = max(phase_max, float(alpha.max()))
        max_mass_drift = max(
            max_mass_drift, abs(float(h_hybrid.sum()) - initial_mass)
        )
        max_population_difference = max(
            max_population_difference,
            float(
                max(
                    np.max(np.abs(f_hybrid - f_classical)),
                    np.max(np.abs(h_hybrid - h_classical)),
                )
            ),
        )

    elapsed = time.perf_counter() - started
    phase_final = h_hybrid.sum(axis=0)
    phase_classical = h_classical.sum(axis=0)
    final_geometry = geometry(phase_final)
    if (
        steps >= 128
        and final_geometry[0] <= initial_geometry[0]
        and final_geometry[1] <= initial_geometry[1]
    ):
        raise AssertionError("dam-break front and wetted width did not advance")

    result = {
        "status": "passed",
        "approach": "M37 hybrid quantum-classical solver",
        "shape_zyx": list(shape),
        "cells": int(np.prod(shape)),
        "steps": steps,
        "fractional_bits": k,
        "physics": asdict(config),
        "gate_execution": (
            "reversible arithmetic and interface-source gate simulators; "
            "classical population arrays and streaming between steps"
        ),
        "physical_quantum_hardware": False,
        "initial_geometry": initial_geometry,
        "final_geometry": final_geometry,
        "phase_range_all_steps": [phase_min, phase_max],
        "maximum_absolute_phase_mass_drift": max_mass_drift,
        "maximum_population_difference_vs_classical": max_population_difference,
        "final_phase_rmse_vs_classical": float(
            np.sqrt(np.mean((phase_final - phase_classical) ** 2))
        ),
        "elapsed_seconds": elapsed,
    }

    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_suffix(".json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        np.savez_compressed(
            output.with_name(output.stem + "_fields.npz"),
            initial_phase=phase_initial.astype(np.float32),
            final_phase=phase_final.astype(np.float32),
            shape_zyx=np.asarray(shape, dtype=np.int32),
            steps=np.asarray(steps, dtype=np.int32),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, default=(4, 8, 16))
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--bits", type=int, default=40)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "results" / "hybrid_reduced_4x8x16_128",
    )
    args = parser.parse_args()
    print(json.dumps(run(args.shape, args.steps, args.bits, args.output), indent=2))


if __name__ == "__main__":
    main()
