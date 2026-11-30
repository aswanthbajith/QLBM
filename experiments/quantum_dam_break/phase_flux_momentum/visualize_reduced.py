"""Plot initial and final phase fields captured at the endpoint of gate evolution."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(source, destination):
    with np.load(source) as data:
        initial = data["initial_phase"].astype(float)
        final = data["final_phase"].astype(float)
        steps = int(data["steps"])
        shape = tuple(int(v) for v in data["shape_zyx"])
    if initial.shape != shape or final.shape != shape:
        raise ValueError("phase-field shape does not match saved grid metadata")
    if not all(np.isfinite(field).all() for field in (initial, final)):
        raise ValueError("phase field contains non-finite values")

    z, y, x = shape
    mid_y = y // 2
    panels = (
        (initial[:, mid_y, :], f"Initial side slice (y={mid_y})"),
        (final[:, mid_y, :], f"Final side slice (y={mid_y})"),
        (initial[0, :, :], "Initial floor plan"),
        (final[0, :, :], "Final floor plan"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
    for ax, (field, title) in zip(axes.flat, panels):
        image = ax.imshow(
            field,
            origin="lower",
            interpolation="nearest",
            vmin=0,
            vmax=1,
            cmap="Blues",
            aspect="auto",
        )
        if field.min() < 0.5 < field.max():
            ax.contour(field, levels=[0.5], colors="darkorange", linewidths=0.8)
        ax.set_title(title)
        ax.set_xlabel("x cell")
        ax.set_ylabel("z cell" if "side" in title else "y cell")
    fig.colorbar(image, ax=axes, label="liquid phase fraction", shrink=0.9)
    fig.suptitle(f"Two-phase QLBM endpoint comparison — {steps} steps, {x}×{y}×{z}")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ written by reduced_scope --field-output")
    parser.add_argument("output", type=Path, help="destination PNG")
    args = parser.parse_args()
    print(render(args.input, args.output))


if __name__ == "__main__":
    main()
