"""Compare two identically configured saved dam-break runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def compare(aer_dir: Path, reference_dir: Path, *, expected_steps: int = 800) -> dict:
    aer_report, ref_report = (
        json.loads((directory / "report.json").read_text())
        for directory in (aer_dir, reference_dir)
    )
    for field in ("grid_xy", "steps_completed", "gravity_lattice_units", "initial_phase_amplitude", "wall"):
        if aer_report[field] != ref_report[field]:
            raise ValueError(f"mismatched inputs: {field}")
    if aer_report["mode"] != "aer" or ref_report["mode"] not in {"classical", "phase_tagged"}:
        raise ValueError("expected an Aer run and a separately executed NumPy reference")
    ledger = np.loadtxt(aer_dir / "aer_streaming_steps.csv", delimiter=",", skiprows=1, ndmin=2)
    assert aer_report["aer_circuit_executions"] == aer_report["steps_completed"] == expected_steps
    np.testing.assert_array_equal(ledger[:, 0], np.arange(1, expected_steps + 1))
    np.testing.assert_allclose(ledger[:, 2], 0, atol=1e-14, rtol=0)

    with np.load(aer_dir / "liquid_fraction.npz") as aer, np.load(reference_dir / "liquid_fraction.npz") as ref:
        np.testing.assert_array_equal(aer["step"], ref["step"])
        a, b = aer["liquid_fraction"], ref["liquid_fraction"]
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
        errors = np.abs(a - b)
        frames = int(len(aer["step"]))
        max_error = float(np.max(errors))
        rms_error = float(np.sqrt(np.mean(errors**2)))

    ah, bh = (
        np.loadtxt(directory / "history.csv", delimiter=",", skiprows=1, ndmin=2)
        for directory in (aer_dir, reference_dir)
    )
    np.testing.assert_array_equal(ah[:, :2], bh[:, :2])
    return {
        "reference_mode": ref_report["mode"],
        "audited_aer_steps": int(ledger.shape[0]),
        "saved_frames_compared": frames,
        "max_liquid_fraction_difference": max_error,
        "rms_liquid_fraction_difference": rms_error,
        "max_saved_volume_difference": float(np.max(np.abs(ah[:, 2] - bh[:, 2]))),
        "front_cells": aer_report["front_cells"],
        "front_difference_cells": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aer_output", type=Path)
    parser.add_argument("reference_output", type=Path)
    parser.add_argument("--expected-steps", type=int, default=800)
    args = parser.parse_args()
    print(json.dumps(compare(args.aer_output, args.reference_output,
                             expected_steps=args.expected_steps), indent=2))


if __name__ == "__main__":
    main()
