"""Replay the saved corrected trajectory and audit the archive/report pair."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from milestone38.dam_break import initial_conditions, write_status

from qlbm.multiphase import Physics, quantize

from .reference import advance


def geometry(alpha):
    wet = alpha >= 0.5
    occupied = np.flatnonzero(wet.any(axis=(0, 1)))
    floor = np.flatnonzero(wet[0].any(axis=1))
    column = np.flatnonzero(wet[:, :, 0].any(axis=1))
    return [
        int(occupied[-1] + 1) if occupied.size else 0,
        int(floor[-1] + 1 - floor[0]) if floor.size else 0,
        int(column[-1] + 1) if column.size else 0,
    ]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def verify(
    directory,
    *,
    expected_scheme="donor",
    expected_steps=1280,
    expected_shape=(16, 16, 32),
):
    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text())
    require(
        report.get("status") == "completed" and report.get("numerical_pass") is True,
        "run did not complete numerical acceptance",
    )
    require(
        expected_steps == report["steps"] == report["completed_steps"],
        "step count mismatch",
    )
    require(
        report["phase_momentum"]
        == report["run_parameters"].get("phase_momentum", "baseline")
        == expected_scheme,
        "phase momentum mode mismatch",
    )
    cfg = Physics(nu_liquid=2.682408846068862e-6, sigma=4.971410711330917e-6)
    require(
        report["config"] == vars(cfg)
        and tuple(report["shape_zyx"]) == tuple(expected_shape)
        and report["fractional_bits"] == 48,
        "incompatible physics, shape, or precision",
    )
    fields = directory / "fields.npz"
    start, offset, host = initial_conditions(expected_shape, cfg)
    S = 1 << 48
    worst_macros = np.zeros(3)
    with np.load(fields, allow_pickle=False) as z:
        t0 = quantize(start, 48)
        np.testing.assert_array_equal(z["initial_ticks"], t0)
        steps = z["steps"]
        hist = z["history"]
        np.testing.assert_array_equal(
            steps, sorted({0, expected_steps, *range(64, expected_steps, 64)})
        )
        require(hist.shape == (expected_steps, 11), "invalid history shape")
        np.testing.assert_array_equal(
            z["history_columns"],
            [
                "step",
                "front",
                "width",
                "height",
                "f_error",
                "h_error",
                "alpha_rmse",
                "speed",
                "min_phase",
                "max_phase",
                "limited_faces",
            ],
        )
        times = {int(t): i for i, t in enumerate(steps)}
        frames = [z[x] for x in ("alpha", "velocity", "pressure")]
        for array, shape in zip(
            frames,
            [
                (len(times), *expected_shape),
                (len(times), 3, *expected_shape),
                (len(times), *expected_shape),
            ],
        ):
            require(
                array.shape == shape and np.isfinite(array).all(),
                "invalid snapshot field",
            )
        require(
            np.isfinite(hist).all() and (hist[:, 4:7] >= 0).all(),
            "nonfinite or negative error history",
        )
        np.testing.assert_array_equal(hist[:, 0], np.arange(1, expected_steps + 1))
        np.testing.assert_array_equal(
            hist[:, 4:7].max(axis=0),
            [report["max_f_error"], report["max_h_error"], report["max_phase_rmse"]],
        )
        require(
            float(hist[:, 4:7].max()) < 1e-8 and hist[:, 7].max() <= 0.1,
            "population or speed guard",
        )
        require(
            report["max_speed"] == hist[:, 7].max()
            and hist[:, 8].min() >= -1e-11
            and hist[:, 9].max() <= 1 + 1e-11,
            "phase/speed history",
        )
        np.testing.assert_array_equal(
            [hist[:, 8].min(), hist[:, 9].max()], report["phase_range"]
        )
        require(
            report["geometry_mismatches"]
            == report["wet_cell_disagreements"]
            == report["phase_mass_tick_drift"]
            == 0,
            "reported conservation or geometry failure",
        )
        cur = t0 / S
        mass = t0[19:].sum(dtype=object)
        hits_total = 0
        for n in range(expected_steps + 1):
            if n:
                cur, hits = advance(cur, cfg, offset, expected_scheme)
                hits_total += hits
                a = cur[19:].sum(axis=0)
                np.testing.assert_array_equal(hist[n - 1, 1:4], geometry(a))
                require(hits == hist[n - 1, 10], "limiter count mismatch")
            if n in times:
                j = times[n]
                d = host.decode(cur[:19], cur[19:])
                for k, (series, ref) in enumerate(zip(frames, (d[0], d[5], d[4]))):
                    worst_macros[k] = max(
                        worst_macros[k], float(abs(series[j] - ref).max())
                    )
                np.testing.assert_array_equal(frames[0][j] >= 0.5, d[0] >= 0.5)
                if n:
                    # The history reports actual gate extrema and speed.
                    gate_a = frames[0][j]
                    np.testing.assert_allclose(
                        [
                            np.linalg.norm(frames[1][j], axis=0).max(),
                            gate_a.min(),
                            gate_a.max(),
                        ],
                        hist[n - 1, 7:10],
                        rtol=0,
                        atol=2e-15,
                    )
        require(
            hits_total == report["reference_limited_face_count"], "total limiter count"
        )
        require(
            np.max(worst_macros) < 1e-8,
            "saved macro fields differ from independent reference",
        )
        np.testing.assert_allclose(cur, z["reference_final"], rtol=0, atol=2e-13)
        end = z["final_ticks"]
        require(
            end.dtype == np.int64
            and end.shape == t0.shape
            and end[19:].sum(dtype=object) == mass,
            "final population shape or mass",
        )
        out = end / S
        err = abs(out - cur)
        np.testing.assert_allclose(
            [
                err[:19].max(),
                err[19:].max(),
                np.sqrt(np.mean((out[19:].sum(axis=0) - cur[19:].sum(axis=0)) ** 2)),
            ],
            hist[-1, 4:7],
            rtol=0,
            atol=2e-13,
        )
        np.testing.assert_array_equal(
            geometry(t0[19:].sum(axis=0) / S), report["initial_geometry"]
        )
        np.testing.assert_array_equal(
            geometry(out[19:].sum(axis=0)), report["final_geometry"]
        )
        for series, arr in zip(
            frames,
            (
                out[19:].sum(axis=0),
                host.decode(out[:19], out[19:])[5],
                host.decode(out[:19], out[19:])[4],
            ),
        ):
            np.testing.assert_array_equal(series[-1], arr)
    return dict(
        status="passed",
        scheme=expected_scheme,
        steps=expected_steps,
        shape_zyx=list(expected_shape),
        snapshots=len(times),
        maximum_saved_phase_velocity_pressure_error=worst_macros.tolist(),
        population_words_at_final=int(end.size),
        phase_mass_ticks=str(mass),
        reference_limited_faces=hits_total,
        reference_all_step_geometry_checked=True,
        all_saved_classifications_checked=True,
        fields_sha256=sha256(fields.read_bytes()).hexdigest(),
        report_sha256=sha256((directory / "report.json").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=1280)
    p.add_argument("--shape", nargs=3, type=int, default=(16, 16, 32))
    args = p.parse_args()
    # A prior pass must never survive a failed replay of changed inputs.
    write_status(args.output, dict(status="running"))
    try:
        result = verify(
            args.directory, expected_steps=args.steps, expected_shape=tuple(args.shape)
        )
    except BaseException as exc:
        write_status(args.output, dict(status="failed", reason=repr(exc)))
        raise
    write_status(args.output, result)
