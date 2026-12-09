"""Plot the final fields and shared-time metrics from fresh benchmark outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NX, NY = 48, 24


def _openlb_final(path: Path) -> np.ndarray:
    values = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    final = values[values[:, 0] == 800]
    if final.shape != (NX * NY, 10) or not np.isfinite(final).all():
        raise ValueError("OpenLB CSV must contain 1,152 finite rows for step 800")
    result = np.empty((NY, NX), dtype=np.float64)
    coordinates = final[:, 1:3].astype(np.int64)
    if not np.array_equal(final[:, 1:3], coordinates):
        raise ValueError("OpenLB coordinates must be integer-valued")
    if len(np.unique(coordinates, axis=0)) != NX * NY:
        raise ValueError("OpenLB final field has duplicate coordinates")
    result[coordinates[:, 1], coordinates[:, 0]] = final[:, 3]
    return result


def main(argv: list[str] | None = None) -> None:
    """Render final fields and shared-time comparison metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("openlb_csv", type=Path)
    parser.add_argument("aer_dir", type=Path)
    parser.add_argument("comparison_dir", type=Path)
    parser.add_argument(
        "--output", type=Path, help="PNG path (default: comparison_dir/comparison.png)"
    )
    args = parser.parse_args(argv)

    with np.load(args.aer_dir / "liquid_fraction.npz", allow_pickle=False) as archive:
        aer_steps = np.asarray(archive["step"], dtype=np.int64)
        aer = np.asarray(archive["liquid_fraction"][-1], dtype=np.float64)
    if not np.array_equal(aer_steps, np.arange(0, 801, 10)) or aer.shape != (NY, NX):
        raise ValueError("Aer output must contain 81 frames on the 48 by 24 grid")
    if not np.isfinite(aer).all():
        raise ValueError("Aer final field contains nonfinite values")

    openlb = _openlb_final(args.openlb_csv)
    metrics = np.genfromtxt(
        args.comparison_dir / "comparison.csv", delimiter=",", names=True
    )
    if metrics.shape != (81,):
        raise ValueError("comparison CSV must contain 81 shared snapshots")
    difference = openlb - aer
    lower = float(min(0.0, aer.min(), openlb.min()))
    upper = float(max(1.0, aer.max(), openlb.max()))
    max_difference = float(np.max(np.abs(difference)))
    if max_difference == 0.0:
        max_difference = np.finfo(np.float64).eps
    output = args.output or (args.comparison_dir / "comparison.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    figure = plt.figure(figsize=(12, 7), layout="constrained")
    grid = figure.add_gridspec(2, 3, height_ratios=(1.0, 0.9))
    panels = (
        (aer, "Aer: liquid fraction", "viridis", lower, upper),
        (openlb, "OpenLB: liquid fraction", "viridis", lower, upper),
        (difference, "OpenLB minus Aer", "RdBu_r", -max_difference, max_difference),
    )
    for index, (field, title, cmap, vmin, vmax) in enumerate(panels):
        axis = figure.add_subplot(grid[0, index])
        image = axis.imshow(
            field,
            origin="lower",
            interpolation="nearest",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            extent=(0, NX, 0, NY),
        )
        if index < 2:
            axis.contour(
                np.arange(NX) + 0.5,
                np.arange(NY) + 0.5,
                field,
                levels=[0.5],
                colors="white",
                linewidths=0.8,
            )
        axis.set(title=title, xlabel="x (cells)")
        if index == 0:
            axis.set_ylabel("y (cells)")
        figure.colorbar(image, ax=axis, orientation="horizontal", shrink=0.75)

    axis = figure.add_subplot(grid[1, :2])
    axis.step(metrics["step"], metrics["aer_front"], where="post", label="Aer")
    axis.step(
        metrics["step"], metrics["openlb_front"],
        where="post", linestyle="--", label="OpenLB",
    )
    axis.set(
        xlabel="Lattice timestep",
        ylabel="Front column (one-based)",
        title="Front trajectory across shared snapshots",
    )
    axis.legend(loc="upper left")
    axis.grid(alpha=0.25)

    axis = figure.add_subplot(grid[1, 2])
    axis.plot(metrics["step"], metrics["phase_rmse"], color="#73408d")
    axis.set(
        xlabel="Lattice timestep",
        ylabel="Liquid-fraction RMSE",
        title="Whole-tank difference",
    )
    axis.grid(alpha=0.25)
    figure.suptitle(
        "Matched 48 × 24 dam break: final fields and shared-time comparison",
        weight="bold",
    )
    figure.savefig(output, dpi=170)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
