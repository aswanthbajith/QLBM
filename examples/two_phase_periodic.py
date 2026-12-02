"""Run the branch's bounded periodic capillary-relaxation example.

This is a periodic two-phase case, not a dam-break benchmark.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from qlbm.multiphase_hybrid import LBMParameters, initialize, macros, run_solver


def parameters() -> LBMParameters:
    """Parameters for the documented reduced-effective-contrast example."""
    rho_liquid = 1.0
    rho_gas = 1.2 / 1000.0
    mobility = 1e-6
    return LBMParameters(
        rho_liquid=rho_liquid,
        rho_gas=rho_gas,
        dynamic_viscosity_liquid=0.1 * rho_liquid,
        dynamic_viscosity_gas=0.1 * rho_gas,
        mobility=mobility,
        phase_coupling=10.0 * mobility,
        bulk_energy=0.001,
        gradient_energy=0.00325,
        max_mach=0.2,
    )


def initial_phase(grid: int, params: LBMParameters, amplitude: float) -> np.ndarray:
    """Create the periodic diffuse ellipse used by the recorded 64x64 case."""
    y, x = np.indices((grid, grid), dtype=np.float64)
    dx = (x - grid / 2.0 + grid / 2.0) % grid - grid / 2.0
    dy = (y - grid / 2.0 + grid / 2.0) % grid - grid / 2.0
    radius = 12.0 * grid / 64.0
    ellipticity = 0.04
    radial = np.sqrt(
        (dx / (1.0 + ellipticity)) ** 2
        + (dy / (1.0 - ellipticity)) ** 2
    )
    interface_scale = np.sqrt(
        2.0 * params.gradient_energy / params.bulk_energy
    )
    return amplitude * np.tanh((radius - radial) / interface_scale)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--mode",
        choices=("classical", "logical_exact", "qiskit_sampled"),
        default="classical",
    )
    parser.add_argument("--shots", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.grid < 4 or args.grid & (args.grid - 1):
        parser.error("--grid must be a power of two and at least 4")
    if args.mode == "qiskit_sampled" and args.shots is None:
        parser.error("--shots is required for qiskit_sampled mode")

    params = parameters()
    phi0 = initial_phase(args.grid, params, amplitude=0.99)
    initial = initialize(
        phi0,
        np.zeros(phi0.shape + (2,), dtype=np.float64),
        params=params,
    )
    result = run_solver(
        initial,
        params,
        steps=args.steps,
        mode=args.mode,
        shots=args.shots,
        seed=args.seed,
    )
    phi, _pressure, _velocity, _mu, _force = macros(result.state, params)
    output = {
        "mode": args.mode,
        "grid": [args.grid, args.grid],
        "steps_completed": result.state.step,
        "effective_initial_density_ratio": float(
            np.max(params.density(phi0)) / np.min(params.density(phi0))
        ),
        "phase_range_final": [float(np.min(phi)), float(np.max(phi))],
        "phase_mass_change": float(np.sum(phi) - np.sum(phi0)),
        "maximum_mach": max(
            (diagnostic.max_mach for diagnostic in result.diagnostics),
            default=0.0,
        ),
        "execution": result.report["execution"],
        "resources": result.report["resources"],
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
