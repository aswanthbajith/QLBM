"""Small gravity-driven 2D dam-break on the hybrid solver's classical backend."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from qlbm.multiphase_hybrid import model
from qlbm.multiphase_hybrid.walled import WalledTank, mirror_scalar


def initial_tank(gravity: float = 8.5e-4, phase_amplitude: float = 0.94) -> tuple[WalledTank, model.LBMState]:
    """Start immediately after removal of a gate: a column at the left wall."""
    ny, nx, h, w = 24, 48, 15, 12
    params = model.LBMParameters(
        rho_liquid=1.0, rho_gas=0.25,
        dynamic_viscosity_liquid=0.09, dynamic_viscosity_gas=0.0225,
        mobility=1e-6, phase_coupling=1e-5,
        bulk_energy=0.001, gradient_energy=0.002,
        gravity=(0.0, -gravity), max_mach=0.16,
    )
    tank = WalledTank((ny, nx), params)
    y, x = np.indices((ny, nx), dtype=float)
    phi = phase_amplitude * np.tanh(np.minimum(w - 0.5 - x, h - 0.5 - y) / 2.0)
    density = params.density(phi)
    # Approximate vertical hydrostatic head in each initial column; the
    # horizontal pressure jump is released at t=0. No moving gate is modeled.
    physical_pressure = gravity * (np.cumsum(density[::-1], axis=0)[::-1] - 0.5 * density)
    grad_phi = model.gradient(mirror_scalar(phi))[tank.crop]
    pressure = (
        physical_pressure + params.gradient_energy * np.sum(grad_phi**2, axis=-1)
    ) / density
    return tank, tank.initialize(phi, pressure)


def front(phi: np.ndarray) -> int:
    """Rightmost liquid-dominant column in the three rows above the floor."""
    wet = np.flatnonzero(np.any(phi[:3] > 0, axis=0))
    return int(wet[-1] + 1) if len(wet) else 0


def run_case(steps: int, save_every: int, gravity: float, phase_amplitude: float):
    tank, state = initial_tank(gravity, phase_amplitude)
    frames = []
    phases = []
    metrics = []
    worst_mach = 0.0
    phase_range = [np.inf, -np.inf]
    volume0 = 0.5 * (float(state.phase.sum()) + tank.nx * tank.ny)
    volume_drift = 0.0
    for t in range(steps + 1):
        # Phase and volume are checked at every step. Collision enforces the
        # low-Mach bound on every step; report observed Mach at saved frames.
        phi = np.sum(state.phase, axis=-1)
        phase_range[0] = min(phase_range[0], float(phi.min()))
        phase_range[1] = max(phase_range[1], float(phi.max()))
        volume_drift = max(volume_drift, abs(float(((phi + 1.0) / 2.0).sum()) - volume0))
        if t % save_every == 0 or t == steps:
            _, velocity = tank.fields(state)
            mach = float(np.max(np.linalg.norm(velocity, axis=-1)) / np.sqrt(model.CS2))
            if mach > tank.params.max_mach:
                raise ArithmeticError(f"exceeded low-Mach limit at step {t}: {mach}")
            worst_mach = max(worst_mach, mach)
            liquid = (phi + 1.0) / 2.0
            metrics.append((t, front(phi), float(liquid.sum()), mach))
            frames.append(t)
            phases.append(liquid.copy())
        if t < steps:
            state = tank.step(state)
    return frames, phases, metrics, worst_mach, phase_range, volume_drift


def save_gif(path: Path, frames: list[int], phases: list[np.ndarray]) -> None:
    """Draw only computed snapshots, without spatial or temporal interpolation."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    im = ax.imshow(phases[0], origin="lower", vmin=0.0, vmax=1.0,
                   cmap="Blues", interpolation="nearest")
    ax.set(xlabel="x (lattice cells)", ylabel="y (lattice cells)")
    for edge in ax.spines.values():
        edge.set_linewidth(2)
    fig.colorbar(im, ax=ax, label="Liquid fraction")

    def draw(i: int):
        im.set_data(phases[i])
        ax.set_title(f"2D tank dam-break | Step {frames[i]} | Front cell {front(2 * phases[i] - 1)}")
        return (im,)

    animation = FuncAnimation(fig, draw, frames=len(frames))
    animation.save(path, writer=PillowWriter(fps=8), dpi=115)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gravity", type=float, default=8.5e-4)
    parser.add_argument("--phase-amplitude", type=float, default=0.94)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("dam_break_results"))
    parser.add_argument("--gif", action="store_true", help="requires matplotlib and Pillow")
    args = parser.parse_args()
    if args.steps < 1 or args.save_every < 1:
        parser.error("--steps and --save-every must be positive")

    if not np.isfinite(args.gravity) or args.gravity <= 0 or not 0 < args.phase_amplitude < 1:
        parser.error("gravity must be positive and phase amplitude in (0, 1)")
    frames, phases, metrics, maximum_mach, phase_range, volume_drift = run_case(
        args.steps, args.save_every, args.gravity, args.phase_amplitude)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "liquid_fraction.npz", step=frames, liquid_fraction=phases)
    np.savetxt(args.output / "history.csv", np.asarray(metrics), delimiter=",",
               header="step,front_cell,liquid_volume,max_mach", comments="")
    report = {
        "grid_xy": [48, 24],
        "steps_completed": args.steps,
        "gravity_lattice_units": args.gravity,
        "initial_phase_amplitude": args.phase_amplitude,
        "phase_range_over_all_steps": phase_range,
        "wall": "closed free-slip specular reflection",
        "execution": "classical D2Q9; no circuit or physical QPU",
        "front_cells": [metrics[0][1], metrics[-1][1]],
        "maximum_liquid_volume_drift": volume_drift,
        "maximum_saved_frame_mach": maximum_mach,
    }
    text = json.dumps(report, indent=2)
    (args.output / "report.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.gif:
        save_gif(args.output / "tank_dam_break.gif", frames, phases)


if __name__ == "__main__":
    main()
