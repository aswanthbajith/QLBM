"""Physical diagnostics on the integrated gate path, with independent floating populations."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from qlbm.multiphase import Physics, build, quantize
from milestone38.dam_break import prepare_phase, write_status
from milestone38.reference import C, W, step


def run(alpha, cfg, steps, measure, velocity=0):
    fields, offset, host = prepare_phase(alpha, cfg)
    if velocity:
        fields[:19] += (3 * W * C[:, 0])[:, None, None, None] * velocity
    ticks = quantize(fields, 48)
    t = build(alpha.shape, cfg, 48, offset, share_faces=True)
    reg = t.bits(steps)
    t.initialize(reg, ticks)
    cur = ticks / t.S
    ref = cur.copy()
    mass = ticks[19:].sum(dtype=object)
    worst = np.zeros(2)
    bounds = [1.0, 0.0]
    rows = []
    for n in range(steps + 1):
        if n in (0, 1, 4, 8, 16, 32, steps):
            rows.append(dict(step=n, **measure(cur, host)))
        if n == steps:
            break
        t.advance(reg, n)
        raw = t.read(reg, n + 1)
        cur = raw / t.S
        ref, _ = step(ref, cfg, offset)
        dif = abs(cur - ref)
        worst = np.maximum(worst, (dif[:19].max(), dif[19:].max()))
        phase = raw[19:].sum(axis=0)
        bounds = [
            min(bounds[0], float(phase.min() / t.S)),
            max(bounds[1], float(phase.max() / t.S)),
        ]
        if (
            phase.sum(dtype=object) != mass
            or bounds[0] < -1e-13
            or bounds[1] > 1 + 1e-13
        ):
            raise AssertionError(("phase invariants", n, bounds))
    if reg[(steps + 1) * t.bank :].any() or worst.max() > 1e-8:
        raise AssertionError(("population validation", worst))
    return dict(
        shape=list(t.shape),
        steps=steps,
        phase_min_max=bounds,
        phase_mass_drift_ticks=0,
        max_f_error=float(worst[0]),
        max_h_error=float(worst[1]),
        measurements=rows,
    )


def diagnose():
    default = Physics(gravity=0)
    results = {}
    shape = (16, 4, 16)
    z, y, x = np.indices(shape, dtype=float) + 0.5
    plane = 0.5 * (1 - np.tanh(2 * (z - 8) / default.xi))

    def stationary(v, host):
        a = v[19:].sum(axis=0)
        return dict(
            phase_drift=float(abs(a - plane).max()),
            max_speed=float(
                np.linalg.norm(host.decode(v[:19], v[19:])[5], axis=0).max()
            ),
        )

    results["stationary_interface"] = run(plane, default, 32, stationary)

    # For a hydrodynamic balance test isolate gravity in a single liquid phase.
    def hydro(v, host):
        d = host.decode(v[:19], v[19:])
        expected = host.gravity * (shape[0] - z)
        return dict(
            pressure_max_error=float(abs(d[4] - expected).max()),
            max_speed=float(np.max(np.linalg.norm(d[5], axis=0))),
        )

    results["hydrostatic_liquid"] = run(
        np.ones(shape), replace(default, gravity=6.25e-5), 16, hydro
    )
    # A perturbed stratified hydrostatic column, with both orientations and zero g.
    cosine = np.cos(2 * np.pi * x / shape[-1])
    amp = 0.4
    for sign, gravity, name in [
        (1, 6.25e-5, "heavy_above"),
        (-1, 6.25e-5, "heavy_below"),
        (1, 0.0, "zero_g"),
    ]:
        alpha = 0.5 * (1 + sign * np.tanh(2 * (z - 8.0 - amp * cosine) / default.xi))

        def displacement(v, host):
            column = v[19:].sum(axis=(0, 1))
            mode = cosine[0]
            return dict(
                column_mode_lu=float(
                    -sign * np.sum((column - column.mean()) * mode) / np.sum(mode**2)
                )
            )

        results["RT_" + name] = run(
            alpha, replace(default, gravity=gravity), 32, displacement
        )
    # Translate a diffuse drop in opposite directions in an otherwise identical closed tank.
    shape = (8, 8, 16)
    z0, y0, x0 = np.indices(shape, dtype=float) + 0.5
    radius = np.sqrt((x0 - 8) ** 2 + (y0 - 4) ** 2 + (z0 - 4) ** 2)
    alpha = 0.5 * (1 - np.tanh(2 * (radius - 2.25) / 2))

    def centroid(v, host):
        a = v[19:].sum(axis=0)
        return dict(centre_x=float(np.sum(a * x0) / a.sum()))

    for u in (-0.01, 0.0, 0.01):
        results[f"advection_{u:g}"] = run(alpha, replace(default, xi=2), 8, centroid, u)
    # Acoustic scaling, fixed physical radius and interface width. Start with zero pressure jump.
    for n in (16, 32):
        z0, y0, x0 = np.indices((n, n, n), dtype=float) + 0.5
        r = np.sqrt((x0 - n / 2) ** 2 + (y0 - n / 2) ** 2 + (z0 - n / 2) ** 2)
        radius = n / 4
        scale = n / 16
        xi = 2 * scale
        cfg = replace(
            default,
            xi=xi,
            nu_liquid=default.nu_liquid * scale,
            sigma=default.sigma * scale,
        )
        alpha = 0.5 * (1 - np.tanh(2 * (r - radius) / xi))
        target = 2 * cfg.sigma / radius
        inside = r <= radius / 2
        outside = (r >= radius + 2 * xi) & (r <= n * 0.55)
        if not outside.any():
            raise ValueError("empty exterior sampling shell")

        def pressure(v, host):
            p = host.decode(v[:19], v[19:])[4]
            jump = float(p[inside].mean() - p[outside].mean())
            return dict(pressure_jump=jump, laplace_target=target, ratio=jump / target)

        results[f"early_droplet_{n}"] = run(alpha, cfg, int(8 * scale), pressure)
    return dict(
        status="completed",
        cases=results,
        scope="Numerical comparison across all evolved populations; RT onset, translation and early droplet pressures are diagnostics. Finite-time pressure is not an equilibrium benchmark.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    write_status(a.report, dict(status="running"))
    try:
        data = diagnose()
    except BaseException as exc:
        write_status(a.report, dict(status="failed", error=str(exc)))
        raise
    write_status(a.report, data)
