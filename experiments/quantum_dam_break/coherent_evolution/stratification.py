"""Separate pressure-initialization and density-ratio effects in the RT diagnostic."""

import argparse
from pathlib import Path
import numpy as np
from milestone21.solver import hydrostatic
from milestone38.dam_break import prepare_phase, write_status
from milestone38.reference import step
from qlbm.multiphase import quantize, build, Physics


def case(
    ratio, sign, gravity, pressure_mode, gates, steps=256, phase_momentum="baseline"
):
    shape = (16, 4, 16)
    z, _, x = np.indices(shape, dtype=float) + 0.5
    wave = np.cos(2 * np.pi * x / shape[-1])
    cfg = Physics(ratio=ratio, gravity=gravity)
    alpha = 0.5 * (1 + sign * np.tanh(2 * (z - 8 - 0.4 * wave) / cfg.xi))
    fields, offset, host = prepare_phase(alpha, cfg)
    if pressure_mode == "planar":
        planar = np.broadcast_to(alpha.mean((1, 2), keepdims=True), shape)
        p = hydrostatic(planar, host.mat(planar)[0], cfg.gravity)
        fields = np.concatenate(host.initialize(alpha, p))
    k = 48
    ticks = quantize(fields, k)
    v = ticks / (1 << k)
    reference_step = step
    if phase_momentum != "baseline":
        from functools import partial
        from phase_flux_momentum.reference import advance

        reference_step = partial(advance, scheme=phase_momentum)
    if gates:
        tape = build(
            shape, cfg, k, offset, share_faces=True, phase_momentum=phase_momentum
        )
        register = tape.bits(steps)
        tape.initialize(register, ticks)
    errors = np.zeros(2)
    rows = []
    for n in range(steps + 1):
        if n in (0, 8, 32, 64, 128, 192, 256):
            a = v[19:].sum(axis=0)
            column = a.sum(axis=0)
            rows.append(
                dict(
                    n=n,
                    column_mode_lu=float(
                        -sign
                        * np.sum((column - column.mean()) * wave[0])
                        / np.sum(wave[0] ** 2)
                    ),
                    min_phase=float(a.min()),
                    max_phase=float(a.max()),
                )
            )
        if n == steps:
            break
        v, _ = reference_step(v, cfg, offset)
        if not np.isfinite(v).all() or np.max(abs(v)) >= 4:
            return dict(status="left_register_domain", step=n + 1, history=rows)
        if gates:
            tape.advance(register, n)
            actual = tape.read(register, n + 1)
            diff = abs(actual / tape.S - v)
            errors = np.maximum(errors, (diff[:19].max(), diff[19:].max()))
            if actual[19:].sum(dtype=object) != ticks[19:].sum(dtype=object):
                raise ArithmeticError("phase mass")
    if gates and register[(steps + 1) * tape.bank :].any():
        raise ArithmeticError("gate workspace")
    return dict(
        status="completed",
        ratio=ratio,
        phase_momentum=phase_momentum,
        heavy_above=bool(sign == 1),
        gravity=gravity,
        initial_pressure=pressure_mode,
        steps=steps,
        history=rows,
        execution="gate and independent reference"
        if gates
        else "independent reference only",
        maximum_gate_reference_errors=errors.tolist() if gates else None,
    )


def study():
    cases = []
    for ratio in (998 / 1.2, 3.0):
        for sign, g, pressure in [
            (1, 6.25e-5, "column"),
            (1, 6.25e-5, "planar"),
            (-1, 6.25e-5, "planar"),
            (1, 0.0, "planar"),
        ]:
            measured = ratio > 800 and sign > 0 and g > 0 and pressure == "planar"
            result = case(ratio, sign, g, pressure, measured)
            cases.append(result)
            print(ratio, sign, g, pressure, result["status"], flush=True)
    return dict(
        status="completed",
        shape=[16, 4, 16],
        cases=cases,
        purpose="Sensitivity to hydrostatic initialization and density ratio in the inherited closed box; no experimental amplitude threshold imposed.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    a = cli.parse_args()
    write_status(a.report, dict(status="running"))
    try:
        result = study()
    except BaseException as exc:
        write_status(a.report, dict(status="failed", error=str(exc)))
        raise
    write_status(a.report, result)
