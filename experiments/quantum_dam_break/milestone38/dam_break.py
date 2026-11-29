"""Gate-level 3D water-air benchmark with independent population comparison."""

import argparse
from dataclasses import asdict
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from milestone21.solver import hydrostatic
from milestone27.solver import ThreeDDamBreak
from .checkpoint import Checkpoint, exclusive_run
from .reference import C, step as float_step
from .solver import quantize
from .step import Physics, build


def initial_conditions(shape, config):
    """M37 initialization; production geometry is exactly 16 by 16 by 32 (z,y,x)."""
    z, y, x = np.indices(shape, dtype=float) + 0.5
    width = shape[1] / 2
    distance = np.maximum.reduce(
        [x - shape[2] * 0.33, z - shape[0] * 0.65, abs(y - shape[1] / 2) - width / 2]
    )
    alpha = 0.5 * (1 - np.tanh(distance / 1.5))
    return prepare_phase(alpha, config)


def prepare_phase(alpha, config):
    """Initialize the closed tank with an explicit density and gravity background."""
    shape = alpha.shape
    host = ThreeDDamBreak(shape=shape, **asdict(config))
    f, h = host.initialize(
        alpha, hydrostatic(alpha, host.mat(alpha)[0], config.gravity)
    )
    background = np.broadcast_to(alpha.mean((1, 2), keepdims=True), shape)
    host.set_hydrostatic_background(background)
    # Store P^{-1} f_bg - collision_bg. Streaming this offset is the original
    # stationary-background subtraction/restoration. Only public setup uses floats.
    old = host.background[0]
    preimage = np.empty_like(old)
    coords = np.indices(shape)
    for i, c in enumerate(C):
        dest = coords + c[::-1, None, None, None]
        valid = np.ones(shape, bool)
        for axis, n in enumerate(shape):
            valid &= (dest[axis] >= 0) & (dest[axis] < n)
        opposite = np.flatnonzero((C == -c).all(axis=1))[0]
        preimage[i] = old[opposite]
        preimage[i][valid] = old[i][tuple(dest[:, valid])]
    return (
        np.concatenate((f, h)),
        preimage - host.reference_collision["reference"],
        host,
    )


def geometry(a):
    wet = a >= 0.5
    body, floor, left = np.argwhere(wet), np.argwhere(wet[0]), np.argwhere(wet[:, :, 0])
    return [
        int(body[:, 2].max() + 1) if body.size else 0,
        int(np.ptp(floor[:, 0]) + 1) if floor.size else 0,
        int(left[:, 0].max() + 1) if left.size else 0,
    ]


def benchmark(
    shape,
    steps,
    k,
    archive=None,
    progress=None,
    *,
    checkpoint_dir=None,
    resume=False,
    checkpoint_every=64,
    share_faces=False,
    recycle_workspace=False,
    phase_momentum="baseline",
    compact_arithmetic=False,
    on_ready=None,
):
    if steps < 1 or checkpoint_every < 1:
        raise ValueError("positive steps and checkpoint interval required")
    cfg = Physics(nu_liquid=2.682408846068862e-06, sigma=4.971410711330917e-06)
    populations, offset, host = initial_conditions(shape, cfg)
    compile_start = perf_counter()
    program = build(
        shape,
        cfg,
        k,
        offset,
        share_faces=share_faces,
        recycle_workspace=recycle_workspace,
        phase_momentum=phase_momentum,
        compact_arithmetic=compact_arithmetic,
    )
    compile_seconds = perf_counter() - compile_start
    ticks = quantize(populations, k)
    banks = program.bits(steps)
    program.initialize(banks, ticks)
    ref = ticks / program.S
    initial_total = int(ticks[19:].sum(axis=0).sum(dtype=object))
    initial_geometry = geometry(ref[19:].sum(axis=0))
    worst = np.zeros(3)
    worst_phase_bound = 0.0
    geometry_mismatches = classifications = limited_faces = 0
    lowest, highest = 1.0, 0.0
    gate_secs = 0.0
    max_speed = 0.0
    snapshots, alpha_frames, velocity_frames, pressure_frames = [], [], [], []
    history = []

    def frame(index, values, details):
        snapshots.append(index)
        alpha_frames.append(values[19:].sum(axis=0))
        pressure_frames.append(details[4])
        velocity_frames.append(details[5])

    frame(0, ref, host.decode(ref[:19], ref[19:]))
    checkpoint = None
    start_step = 0
    if checkpoint_dir is not None:
        spec = dict(format=1, shape=list(shape), steps=steps, k=k, config=asdict(cfg))
        if compact_arithmetic:
            spec["arithmetic_compiler"] = "baugh-wooley-and-rounded-shifts-v2"
        if phase_momentum != "baseline":
            spec["phase_momentum"] = phase_momentum
        if share_faces:
            spec["face_compiler"] = "undirected-tie-v1"
        if recycle_workspace:
            spec["workspace_compiler"] = "last-use-routes-v1"
        checkpoint = Checkpoint(Path(checkpoint_dir), spec, ticks, offset)
        if resume:
            start_step, data = checkpoint.restore(banks, program.bank, steps)
            ref, worst = data["ref"], data["worst"]
            worst_phase_bound, lowest, highest, max_speed, gate_secs = map(
                float, data["extrema"]
            )
            geometry_mismatches, classifications, limited_faces = map(
                int, data["counts"]
            )
            snapshots = data["snapshots"].tolist()
            alpha_frames = list(data["alpha"])
            velocity_frames = list(data["velocity"])
            pressure_frames = list(data["pressure"])
            history = data["history"].tolist()
    if on_ready:
        on_ready(start_step)
    if resume and progress:
        progress(start_step, worst.tolist(), gate_secs)
    reference_step = float_step
    if phase_momentum != "baseline":
        from functools import partial
        from phase_flux_momentum.reference import advance

        reference_step = partial(advance, scheme=phase_momentum)
    for i in range(start_step, steps):
        start = perf_counter()
        program.advance(banks, i)
        gate_secs += perf_counter() - start
        raw = program.read(banks, i + 1)
        out = raw / program.S
        ref, hits = reference_step(ref, cfg, offset)
        limited_faces += hits
        alpha, ref_alpha = out[19:].sum(axis=0), ref[19:].sum(axis=0)
        bound = max(0.0, -float(alpha.min()), float(alpha.max()) - 1)
        worst_phase_bound = max(worst_phase_bound, bound)
        lowest, highest = (
            min(lowest, float(alpha.min())),
            max(highest, float(alpha.max())),
        )
        decoded = host.decode(out[:19], out[19:])
        speed = np.linalg.norm(decoded[5], axis=0).max()
        if (i + 1) % 64 == 0 or i + 1 == steps:
            frame(i + 1, out, decoded)
        max_speed = max(max_speed, float(speed))
        error = np.array(
            [
                abs(ref[:19] - out[:19]).max(),
                abs(ref[19:] - out[19:]).max(),
                np.sqrt(np.mean((alpha - ref_alpha) ** 2)),
            ]
        )
        worst = np.maximum(worst, error)
        measured, expected = geometry(alpha), geometry(ref_alpha)
        history.append(
            [
                i + 1,
                *measured,
                *error,
                float(speed),
                float(alpha.min()),
                float(alpha.max()),
                hits,
            ]
        )
        geometry_mismatches += measured != expected
        classifications += np.count_nonzero((alpha >= 0.5) != (ref_alpha >= 0.5))
        if (
            not np.isfinite(error).all()
            or speed > 0.1
            or bound > 1e-11
            or int(raw[19:].sum(axis=0).sum(dtype=object)) != initial_total
        ):
            raise ArithmeticError(
                f"physical-domain or conservation failure at step {i + 1}"
            )
        if checkpoint and ((i + 1) % checkpoint_every == 0 or i + 1 == steps):
            checkpoint.save(
                banks,
                program.bank,
                i + 1,
                ref=ref,
                worst=worst,
                extrema=[worst_phase_bound, lowest, highest, max_speed, gate_secs],
                counts=[geometry_mismatches, classifications, limited_faces],
                snapshots=snapshots,
                alpha=alpha_frames,
                velocity=velocity_frames,
                pressure=pressure_frames,
                history=history,
            )
        if progress:
            progress(i + 1, worst.tolist(), gate_secs)
    # The last complete checkpoint can also be resumed for final verification.
    raw = program.read(banks, steps)
    measured = geometry(raw[19:].sum(axis=0) / program.S)
    # Scratch must be clean and bank zero must still contain the input.
    if np.any(banks[(steps + 1) * program.bank :]) or not np.array_equal(
        program.read(banks, 0), ticks
    ):
        raise ArithmeticError("workspace or input failure")
    report = dict(
        steps=steps,
        shape_zyx=list(shape),
        cells=program.n,
        fractional_bits=k,
        phase_momentum=phase_momentum,
        config=asdict(cfg),
        max_f_error=worst[0],
        max_h_error=worst[1],
        max_phase_rmse=worst[2],
        phase_range=[lowest, highest],
        worst_phase_bound=worst_phase_bound,
        phase_mass_tick_drift=0,
        reference_limited_face_count=limited_faces,
        max_speed=max_speed,
        geometry_mismatches=geometry_mismatches,
        wet_cell_disagreements=int(classifications),
        initial_geometry=initial_geometry,
        final_geometry=measured,
        gate_seconds=gate_secs,
        classical_setup="M37 finite-width initial condition and stationary hydrostatic offset",
        circuit_build_seconds=compile_seconds,
        preparation_X=sum(int(b).bit_count() for b in banks[: program.bank].ravel()),
        resources=program.resources(steps),
    )
    report["numerical_pass"] = bool(
        max(worst) < 1e-8 and not geometry_mismatches and not classifications
    )
    if archive:
        with tempfile.NamedTemporaryFile(
            dir=Path(archive).parent, suffix=".npz", delete=False
        ) as staging:
            path = staging.name
        try:
            np.savez_compressed(
                path,
                initial_ticks=ticks,
                final_ticks=raw,
                reference_final=ref,
                steps=snapshots,
                alpha=alpha_frames,
                velocity=velocity_frames,
                pressure=pressure_frames,
                history=history,
                history_columns=[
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
            os.replace(path, archive)
        finally:
            Path(path).unlink(missing_ok=True)
    return report


def write_status(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            json.dump(data, file, indent=2, allow_nan=False)
            file.write("\n")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", type=int, nargs=3, default=(4, 4, 8), metavar=("Z", "Y", "X")
    )
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--bits", type=int, default=48)
    parser.add_argument(
        "--output", type=Path, required=True, help="new output directory for this run"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="restore this run from its last committed checkpoint",
    )
    parser.add_argument("--checkpoint-every", type=int, default=64)
    parser.add_argument(
        "--keep-history",
        action="store_true",
        help="retain packed gate banks for independent population comparison",
    )
    parser.add_argument(
        "--share-faces",
        action="store_true",
        help="share the rounded pressure products on undirected faces",
    )
    parser.add_argument(
        "--recycle-workspace",
        action="store_true",
        help="reuse physical wires after their final stencil or constant use",
    )
    parser.add_argument(
        "--phase-momentum",
        choices=("baseline", "centered", "donor"),
        default="baseline",
    )
    parser.add_argument(
        "--compact-arithmetic",
        action="store_true",
        help="use signed partial products, exact rounded shifts and donor routing",
    )
    args = parser.parse_args()
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
    with exclusive_run(args.output):
        run(args)


def run(args):
    path = args.output / "report.json"
    parameters = dict(
        shape=list(args.shape),
        steps=args.steps,
        bits=args.bits,
        share_faces=getattr(args, "share_faces", False),
    )
    if getattr(args, "compact_arithmetic", False):
        parameters["compact_arithmetic"] = True
    if getattr(args, "phase_momentum", "baseline") != "baseline":
        parameters["phase_momentum"] = args.phase_momentum
    if getattr(args, "recycle_workspace", False):
        parameters["recycle_workspace"] = True
    status = {
        "status": "running",
        "completed_steps": 0,
        "requested_steps": args.steps,
        "run_parameters": parameters,
    }
    active = False
    previous = {}
    if args.resume:
        previous = json.loads(path.read_text())
        if previous.get("status") == "completed":
            raise ValueError("run has already completed")
        if previous.get("run_parameters", parameters) != parameters:
            raise ValueError("requested settings differ from the recorded run")
        if not (args.output / "checkpoint.npz").is_file():
            raise ValueError("no committed checkpoint in this run")
    else:
        write_status(path, status)

    def ready(committed_step):
        nonlocal active
        active = True
        status["completed_steps"] = committed_step
        write_status(path, status)

    def progress(index, errors, seconds):
        status.update(
            completed_steps=index, maximum_errors=errors, gate_seconds=seconds
        )
        if index == 1 or index % 16 == 0:
            write_status(path, status)
            print(
                f"step {index}, max f/h/phase-RMSE {errors}, gate seconds {seconds:.2f}",
                flush=True,
            )

    try:
        result = benchmark(
            tuple(args.shape),
            args.steps,
            args.bits,
            args.output / "fields.npz",
            progress,
            checkpoint_dir=args.output,
            resume=args.resume,
            checkpoint_every=args.checkpoint_every,
            share_faces=getattr(args, "share_faces", False),
            recycle_workspace=getattr(args, "recycle_workspace", False),
            phase_momentum=getattr(args, "phase_momentum", "baseline"),
            compact_arithmetic=getattr(args, "compact_arithmetic", False),
            on_ready=ready,
        )
    except BaseException as exc:
        if args.resume and not active:
            # Keep the last successful progress and original configuration. The
            # committed bank file and its authentication data are never overwritten.
            status = dict(previous)
        status.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
        write_status(path, status)
        raise
    accepted = result["numerical_pass"]
    write_status(
        path,
        dict(
            result,
            run_parameters=parameters,
            status="completed" if accepted else "failed",
            completed_steps=args.steps,
        ),
    )
    if not accepted:
        raise SystemExit(1)
    # A completed archive and report have been published before reclaiming scratch space.
    if not getattr(args, "keep_history", False):
        for name in ("history.u64", "checkpoint.npz"):
            (args.output / name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
