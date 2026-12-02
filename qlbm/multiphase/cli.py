"""Command-line runner for a small reversible D3Q19/D3Q7 example."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import evolve
from .initialization import dam_break_populations
from .step import Physics


def _parser():
    parser = argparse.ArgumentParser(
        description=(
            "Run a small D3Q19/D3Q7 two-phase case in the classical "
            "bit-packed reversible-gate simulator."
        )
    )
    parser.add_argument("--shape", nargs=3, type=int, default=(2, 2, 2), metavar=("Z", "Y", "X"))
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--precision", type=int, choices=(32, 40, 48), default=32)
    parser.add_argument("--axis", choices=("x", "y", "z"), default="x")
    parser.add_argument("--fill-fraction", type=float, default=0.5)
    parser.add_argument("--pressure", type=float, default=1.0)
    parser.add_argument("--gravity", type=float, default=Physics.primary_validation().gravity)
    parser.add_argument("--sigma", type=float, default=0.0)
    parser.add_argument("--storage", choices=("history", "budgeted"), default="budgeted")
    parser.add_argument("--share-faces", action="store_true")
    parser.add_argument("--recycle-workspace", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("two_phase_output.npz"))
    return parser


def main(argv=None):
    """Run the command-line example and save populations plus run metadata."""
    args = _parser().parse_args(argv)
    if args.steps < 1:
        raise SystemExit("--steps must be positive")
    try:
        initial = dam_break_populations(
            args.shape,
            axis=args.axis,
            fill_fraction=args.fill_fraction,
            pressure=args.pressure,
        )
        config = replace(
            Physics.primary_validation(), gravity=args.gravity, sigma=args.sigma
        )
        final = evolve(
            initial,
            args.steps,
            config=config,
            k=args.precision,
            storage=args.storage,
            share_faces=args.share_faces,
            recycle_workspace=args.recycle_workspace,
        )
    except (TypeError, ValueError) as error:
        raise SystemExit(str(error)) from error

    if not np.isfinite(final).all():
        raise FloatingPointError("the solver produced a non-finite population")
    initial_phase = initial[19:].sum(axis=0)
    final_phase = final[19:].sum(axis=0)
    metadata = {
        "solver": "reversible signed-population D3Q19/D3Q7 QLBM",
        "shape_zyx": list(args.shape),
        "steps": args.steps,
        "fractional_bits": args.precision,
        "tick_scale": 1 << args.precision,
        "rounding": "numpy.rint (nearest, ties to even); local phase-sum residue assigned to h0",
        "units": "lattice units; phase fraction is sum of the seven D3Q7 populations",
        "physics": asdict(config),
        "execution": {
            "mode": "classical bit-packed simulation of compiled reversible operations",
            "physical_qpu_execution": False,
            "quantum_advantage_claimed": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        initial_populations=initial,
        final_populations=final,
        initial_phase_fraction=initial_phase,
        phase_fraction=final_phase,
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "shape_zyx": list(args.shape),
                "steps": args.steps,
                "initial_phase_volume": float(initial_phase.sum()),
                "final_phase_volume": float(final_phase.sum()),
                "physical_qpu_execution": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
