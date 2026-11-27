"""Verify the completed M38 trajectory against the saved M30 and M37 runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .dam_break import geometry, write_status


STEPS = 1280
GRID = (16, 16, 32)
SAVED = np.arange(0, STEPS + 1, 64)
LIMITS = dict(
    phase_rmse=1e-8,
    velocity_max_abs=1e-7,
    pressure_max_abs=1e-8,
    final_f_max_abs=1e-7,
    final_h_max_abs=1e-7,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(a, shape, name):
    require(
        a.shape == shape and np.isfinite(a).all(), f"invalid {name} shape or values"
    )
    return a


def schedule(recorded, expected, label):
    require(
        np.array_equal(recorded, expected), f"incomplete or duplicate {label} timesteps"
    )


def signature(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(candidate, baseline, mode):
    report = json.loads((candidate / "report.json").read_text())
    legacy = json.loads((baseline / "report.json").read_text())
    require(
        report.get("status") == "completed"
        and report.get("numerical_pass") is True
        and report.get("steps") == report.get("completed_steps") == STEPS
        and tuple(report["shape_zyx"]) == GRID
        and report["fractional_bits"] == 48,
        "candidate needs a completed, accepted 48-bit production run",
    )
    require(
        legacy.get("status") == "completed"
        and legacy["steps"] == STEPS
        and legacy["mode"] == mode,
        "incomplete or incorrect archived run",
    )
    cfg = legacy["configuration"]
    require(
        tuple(cfg["shape"]) == GRID
        and all(
            cfg[k] == report["config"][k]
            for k in ("gravity", "sigma", "nu_liquid", "tau_phase", "xi")
        ),
        "physics configuration mismatch",
    )

    with (baseline / "history.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    h = np.array(
        [
            [float(row[n]) for n in ("step", "front", "floor_width", "left_height")]
            for row in history
        ]
    )
    finite(h, (STEPS + 1, 4), "archived geometry")
    schedule(h[:, 0], np.arange(STEPS + 1), "archived history")

    with (
        np.load(candidate / "fields.npz") as a,
        np.load(baseline / "fields.npz") as b,
        np.load(baseline / "final_populations.npz") as end,
    ):
        for data in (a, b):
            schedule(data["steps"], SAVED, "snapshots")
        columns = a["history_columns"].tolist()
        require(len(columns) == len(set(columns)), "duplicate history column")
        records = finite(a["history"], (STEPS, len(columns)), "candidate history")
        steps, front, width, height = (
            records[:, columns.index(v)] for v in ("step", "front", "width", "height")
        )
        schedule(steps, np.arange(1, STEPS + 1), "candidate history")
        trajectory = np.vstack(
            (report["initial_geometry"], np.column_stack((front, width, height)))
        )
        require(
            np.array_equal(trajectory[-1], report["final_geometry"]),
            "geometry/report mismatch",
        )
        differences = {}
        for name in ("alpha", "pressure", "velocity"):
            dims = (len(SAVED), 3, *GRID) if name == "velocity" else (len(SAVED), *GRID)
            left, right = finite(a[name], dims, name), finite(b[name], dims, name)
            delta = left - right
            rms = np.sqrt(np.mean(delta.reshape(len(SAVED), -1) ** 2, axis=1))
            differences[name] = dict(
                max_abs=float(np.max(np.abs(delta))),
                max_frame_rmse=float(rms.max()),
                worst_rmse_step=int(SAVED[rms.argmax()]),
            )
            if name == "alpha":
                wet = int(np.count_nonzero((left >= 0.5) != (right >= 0.5)))
                for idx, frame in zip(SAVED, left, strict=True):
                    require(
                        np.array_equal(trajectory[idx], geometry(frame)),
                        "snapshot/history geometry mismatch",
                    )
                for key, frame in (
                    ("initial_ticks", left[0]),
                    ("final_ticks", left[-1]),
                ):
                    ticks = finite(a[key], (26, *GRID), key)
                    require(
                        ticks.dtype.kind == "i"
                        and np.array_equal(frame, ticks[19:].sum(axis=0) / (1 << 48)),
                        "phase/population mismatch",
                    )
        final = a["final_ticks"] / (1 << 48)
        fmax = float(
            abs(final[:19] - finite(end["f"], (19, *GRID), "archived f")).max()
        )
        hmax = float(abs(final[19:] - finite(end["h"], (7, *GRID), "archived h")).max())

    values = dict(
        phase_rmse=differences["alpha"]["max_frame_rmse"],
        velocity_max_abs=differences["velocity"]["max_abs"],
        pressure_max_abs=differences["pressure"]["max_abs"],
        final_f_max_abs=fmax,
        final_h_max_abs=hmax,
    )
    geometry_counts = {
        name: int(v)
        for name, v in zip(
            ("front", "width", "height"),
            np.count_nonzero(trajectory != h[:, 1:], axis=0),
            strict=True,
        )
    }
    checks = {k: values[k] < lim for k, lim in LIMITS.items()}
    checks.update(wet_cells=wet == 0, geometry=sum(geometry_counts.values()) == 0)
    return dict(
        numerical_pass=all(checks.values()),
        checks=checks,
        limits=LIMITS,
        values=values,
        wet_classification_disagreements=wet,
        geometry_mismatches=geometry_counts,
        geometry_rows=len(trajectory),
        snapshots=len(SAVED),
        fields=differences,
        input_sha256={
            n: signature(baseline / n)
            for n in (
                "fields.npz",
                "final_populations.npz",
                "report.json",
                "history.csv",
            )
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "m30", "m37", "report"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    write_status(args.report, {"status": "running"})
    try:
        results = {
            name: compare(args.candidate, baseline, mode)
            for name, baseline, mode in (
                ("M30_classical", args.m30, "reference"),
                ("M37_hybrid", args.m37, "gate"),
            )
        }
    except BaseException as exc:
        write_status(args.report, dict(status="failed", error=str(exc)))
        raise
    ok = all(result["numerical_pass"] for result in results.values())
    write_status(
        args.report,
        dict(
            status="completed" if ok else "failed",
            numerical_pass=ok,
            comparisons=results,
        ),
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
