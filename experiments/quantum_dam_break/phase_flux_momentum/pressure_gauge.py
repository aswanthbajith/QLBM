"""Test full density-weighted streaming on a uniform-pressure interface.

The comparator enforces the frozen-source raw-momentum budget with the existing
pressure-based collision. Its compatibility with a uniform physical pressure is
evaluated independently from this algebraic identity.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from milestone27.solver import ThreeDDamBreak
from milestone38.dam_break import write_status
from milestone38.reference import C, W, pull

from qlbm.multiphase import Physics, build, quantize

from .reference import advance, balance, moment


def candidate(values, cfg, mode):
    if mode == "baseline":
        return advance(values, cfg, scheme="baseline")[0]
    out, _, info = advance(values, cfg, scheme="donor", diagnostics=True)
    if mode == "donor":
        return out
    if mode != "density_weighted":
        raise ValueError(mode)
    # Swap exactly the provisional bulk momentum. Keep the closed-face excess
    # mass current, original pressure representation and original collision.
    m_bulk = moment(pull(info["rho_old"] * info["f_post"], C))
    delta = (m_bulk - info["rho_adv"] * info["provisional_moment"]) / info["rho_new"]
    out[:19] += 3 * W[:, None, None, None] * np.einsum("id,d...->i...", C, delta)
    return out


def pressure_case(n, ratio, mode, p0, steps, with_gates=False):
    shape = (n, 4, 4)
    cfg = Physics(ratio=ratio, gravity=0, sigma=0, xi=n / 8)
    host = ThreeDDamBreak(shape=shape, **asdict(cfg))
    z = np.indices(shape)[0] + 0.5
    alpha = 0.5 * (1 + np.tanh(2 * (z - n / 2) / cfg.xi))
    p = np.full(shape, p0)
    f, h = host.initialize(alpha, p)
    ticks = quantize(np.concatenate((f, h)), 48)
    initial = ticks / (1 << 48)
    cur = initial.copy()
    if with_gates:
        t = build(
            shape,
            cfg,
            48,
            share_faces=True,
            recycle_workspace=True,
            phase_momentum=mode,
            compact_arithmetic=True,
        )
        regs = t.bits(steps)
        t.initialize(regs, ticks)
    d0 = host.decode(cur[:19], cur[19:])
    records = []
    largest = 0.0
    first_budget = None
    for it in range(1, steps + 1):
        prev = cur
        cur = candidate(prev, cfg, mode)
        if it == 1:
            _, _, info = advance(prev, cfg, scheme="donor", diagnostics=True)
            b = balance(prev, cur, info)
            first_budget = (
                np.asarray(b["observed"]) - b["collision"] - b["wall"]
            ).tolist()
        actual = cur
        if with_gates:
            t.advance(regs, it - 1)
            actual = t.read(regs, it) / t.S
            largest = max(largest, float(np.max(abs(actual - cur))))
        d = host.decode(actual[:19], actual[19:])
        if it in (1, steps):
            inter = (alpha[:, 2, 2] > 0.05) & (alpha[:, 2, 2] < 0.95)
            speed = np.linalg.norm(d[5], axis=0)
            records.append(
                dict(
                    step=it,
                    max_speed=float(speed.max()),
                    interface_peak_speed=float(speed[:, 2, 2][inter].max()),
                    pressure_range=float(np.ptp(d[4])),
                    max_pressure_change=float(np.max(abs(d[4] - p0))),
                )
            )
    if with_gates:
        assert largest < 2e-10 and not regs[(steps + 1) * t.bank :].any()
    return dict(
        n=n,
        density_ratio=ratio,
        scheme=mode,
        uniform_physical_pressure=p0,
        initial_max_speed=float(np.max(np.linalg.norm(d0[5], axis=0))),
        first_raw_budget_residual=first_budget,
        records=records,
        gate_checked=with_gates,
        max_gate_float_population_error=largest if with_gates else None,
    )


def study():
    rows = []
    for n in (16, 32, 64):
        for mode in ("baseline", "donor", "density_weighted"):
            for p0 in (0.0, 1e-5):
                rows.append(
                    pressure_case(n, 998 / 1.2, mode, p0, 8, mode == "donor" and p0 > 0)
                )
    for mode in ("donor", "density_weighted"):
        rows.append(pressure_case(32, 1.0, mode, 1e-5, 8, mode == "donor"))
    return dict(
        status="completed",
        method="zero gravity and surface tension, uniform pressure, planar density interface in a closed tank",
        steps=8,
        results=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    dest = cli.parse_args().report
    write_status(dest, dict(status="running"))
    try:
        result = study()
    except BaseException as exc:
        write_status(dest, dict(status="failed", reason=repr(exc)))
        raise
    write_status(dest, result)
