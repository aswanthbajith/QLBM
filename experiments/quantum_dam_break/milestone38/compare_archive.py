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


def verify_history(report, records, columns):
    """Recompute the declared errors, extrema and domain guards from every history row."""
    for name, field in (
        ("max_f_error", "f_error"),
        ("max_h_error", "h_error"),
        ("max_phase_rmse", "alpha_rmse"),
        ("max_speed", "speed"),
    ):
        values = records[:, columns.index(field)]
        limit = 0.1 if field == "speed" else 1e-8
        require(
            (values >= 0).all()
            and values.max() == report[name]
            and values.max() <= limit,
            f"history/report mismatch or tolerance failure for {field}",
        )
    low = float(records[:, columns.index("min_phase")].min())
    high = float(records[:, columns.index("max_phase")].max())
    require(
        [low, high] == report["phase_range"]
        and max(0.0, -low, high - 1) == report["worst_phase_bound"] <= 1e-11,
        "invalid phase bounds in report or history",
    )
    require(
        report["phase_mass_tick_drift"] == 0
        and report["wet_cell_disagreements"] == 0
        and report["geometry_mismatches"] == 0,
        "candidate failed a trajectory invariant",
    )


def check_material_fields(archive, config, mode):
    """Cross-check the candidate material ratios against the archived spatial fields."""
    a = archive["alpha"]
    rho = finite(archive["rho"], a.shape, "archived density")
    mu = finite(archive["mu"], a.shape, "archived dynamic viscosity")
    ratio, mu_ratio = config["ratio"], config["mu_ratio"]
    require(
        np.isfinite([ratio, mu_ratio]).all() and ratio >= 1 and mu_ratio > 0,
        "invalid material ratios",
    )
    predicted_rho = a + (1 - a) / ratio
    predicted_mu = config["nu_liquid"] * (a + (1 - a) / mu_ratio)
    density_error = float(np.max(abs(predicted_rho - rho)))
    viscosity_error = float(np.max(abs(predicted_mu - mu)))
    # The archived hybrid material register has its own fixed-point rounding.
    limits = (2e-12, 2e-12) if mode == "gate" else (5e-15, 1e-20)
    require(
        density_error <= limits[0] and viscosity_error <= limits[1],
        "material law disagrees with archived density or viscosity",
    )
    return {"density": density_error, "dynamic_viscosity": viscosity_error}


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
        verify_history(report, records, columns)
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
        diagnostics = {
            "material_field_max_abs": check_material_fields(b, report["config"], mode)
        }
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
            if name == "velocity":
                diagnostics["largest_saved_spanwise_speed"] = float(
                    np.abs(left[:, 1]).max()
                )
            if name == "alpha":
                centers = np.arange(GRID[0]) + 0.5
                layers = left.sum(axis=(2, 3))
                center_z = (layers @ centers) / layers.sum(axis=1)
                archived_z = np.array([float(history[j]["com_z"]) for j in SAVED])
                diagnostics["initial_vertical_center_of_mass"] = float(center_z[0])
                diagnostics["final_vertical_center_of_mass"] = float(center_z[-1])
                diagnostics["max_saved_center_z_disagreement"] = float(
                    np.max(np.abs(center_z - archived_z))
                )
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
        ref = finite(a["reference_final"], (26, *GRID), "final independent reference")
        endpoint_errors = [
            abs(final[:19] - ref[:19]).max(),
            abs(final[19:] - ref[19:]).max(),
            np.sqrt(np.mean((final[19:].sum(axis=0) - ref[19:].sum(axis=0)) ** 2)),
        ]
        recorded_errors = [
            records[-1, columns.index(v)] for v in ("f_error", "h_error", "alpha_rmse")
        ]
        require(
            np.array_equal(endpoint_errors, recorded_errors),
            "endpoint/reference history mismatch",
        )
        phase_masses = [
            int(a[name][19:].sum(axis=0).sum(dtype=object))
            for name in ("initial_ticks", "final_ticks")
        ]
        require(phase_masses[0] == phase_masses[1], "endpoint phase mass mismatch")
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
        diagnostics=diagnostics,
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
