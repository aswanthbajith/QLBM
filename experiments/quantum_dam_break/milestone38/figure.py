"""Render the measured front, population errors and interface refinement."""

from argparse import ArgumentParser
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np


def render(run, reference, study, output):
    report = json.loads((run / "report.json").read_text())
    if report.get("status") != "completed" or not report.get("numerical_pass"):
        raise ValueError("complete accepted trajectory required")
    with (
        np.load(run / "fields.npz") as candidate,
        np.load(reference / "fields.npz") as old,
    ):
        steps = candidate["steps"]
        if not np.array_equal(steps, old["steps"]):
            raise ValueError("snapshot grids differ")
        alpha, prior = candidate["alpha"], old["alpha"]
        history = candidate["history"]
        columns = candidate["history_columns"].tolist()
    records = json.loads(study.read_text())["records"]
    slots = [list(steps).index(t) for t in (0, 640, 1280)]
    blue, red = "#195686", "#be4b29"
    fig = plt.figure(figsize=(12.4, 8.3), layout="constrained")
    grid = fig.add_gridspec(2, 6, height_ratios=[1, 1.12])
    planes = []
    for col, i in enumerate(slots):
        ax = fig.add_subplot(grid[0, 2 * col : 2 * col + 2])
        floor, ref_floor = alpha[i, 0], prior[i, 0]
        y, x = np.indices(floor.shape)
        planes.append(ax)
        colors = ax.imshow(
            floor, origin="lower", cmap="Blues", vmin=0, vmax=1, interpolation="nearest"
        )
        ax.contour(x, y, floor, levels=[0.5], colors=[red], linewidths=2.1)
        ax.contour(
            x,
            y,
            ref_floor,
            levels=[0.5],
            colors=["#0a2436"],
            linestyles="dashed",
            linewidths=1.1,
        )
        ax.set(
            title=f"Near-floor liquid fraction  |  step {steps[i]}",
            xlabel="Downstream cell, x",
            yticks=[0, 5, 10, 15],
        )
        if col == 0:
            ax.set_ylabel("Spanwise cell, y")
            handles = [
                Line2D([], [], color=red, lw=2, label="M38 contour"),
                Line2D([], [], color="#0a2436", lw=1.1, ls="--", label="M30 contour"),
            ]
            ax.legend(
                handles=handles,
                title="α = 0.5",
                title_fontsize=8,
                fontsize=8,
                loc="upper right",
            )
    fig.colorbar(
        colors,
        ax=planes,
        ticks=[0, 0.5, 1],
        label="Liquid fraction α",
        shrink=0.62,
        pad=0.014,
    )
    a = fig.add_subplot(grid[1, :3])
    idx = {n: columns.index(n) for n in ("step", "f_error", "h_error", "alpha_rmse")}
    for n, style, color, label in [
        ("f_error", "-", blue, "Hydrodynamic populations, max"),
        ("h_error", "-", red, "Phase populations, max"),
        ("alpha_rmse", "--", "#297159", "Liquid fraction, RMSE"),
    ]:
        a.semilogy(
            history[:, idx["step"]],
            history[:, idx[n]],
            style,
            color=color,
            lw=1.4,
            label=label,
        )
    a.set(
        title="Error against the independent 3D equations",
        xlabel="Timestep",
        ylabel="Absolute difference (lattice units)",
        xlim=(0, 1280),
    )
    a.legend(fontsize=8, loc="lower right")
    a.grid(alpha=0.2, which="both")
    b = fig.add_subplot(grid[1, 3:])
    n = np.array([r["normal_cells"] for r in records])
    error = np.array([100 * r["viscous_correction_relative_l2"] for r in records])
    b.loglog(n, error, "o-", color=blue, lw=2, label="Measured viscous correction")
    b.loglog(
        n,
        error[0] * (n / n[0]) ** (-2),
        "--",
        color="#69787f",
        label="Second-order slope",
    )
    b.set(
        xticks=n,
        xticklabels=n,
        title="Constant-traction manufactured interface",
        xlabel="Cells across the domain normal to the interface",
        ylabel="Relative L2 error (%)",
    )
    b.xaxis.set_minor_formatter(NullFormatter())
    b.margins(x=0.13, y=0.13)
    b.grid(alpha=0.2, which="both")
    b.legend(fontsize=8)
    for x, y in zip(n, error, strict=True):
        b.annotate(
            f"{y:.2f}%",
            (x, y),
            xytext=(-8, 8),
            textcoords="offset points",
            ha="right",
            fontsize=8,
        )
    fig.suptitle(
        "Coupled two-phase QLBM  |  trajectory and interface tests",
        fontsize=17,
        weight="bold",
    )
    fig.savefig(output, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("run", "m30", "interface_study", "figure"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    render(a.run, a.m30, a.interface_study, a.figure)
