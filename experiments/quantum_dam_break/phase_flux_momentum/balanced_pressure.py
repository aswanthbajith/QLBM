"""Connected pressure-gauge, physical impulse and capillary verification."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from milestone38.dam_break import write_status
from milestone38.integer_check import block_reference
from milestone38.reference import C, V, W, macroscopic
from qlbm.multiphase import Physics, build, quantize
from .reference import advance, moment


def initial(alpha, p, cfg, ux=0, *, paired_capillary=False):
    """Prepare equal physical velocity under different static pressure gauges."""
    rho = 1 / cfg.ratio + (1 - 1 / cfg.ratio) * alpha
    cu = C[:, 0, None, None, None] * ux
    w = W[:, None, None, None]
    eq = w * (3 * p / rho + 3 * cu + 4.5 * cu**2 - 1.5 * ux**2)
    h = V[:, None, None, None] * alpha * (1 + 4 * cu[:7])
    values = np.concatenate((eq, h))
    for _ in range(3):
        accel = macroscopic(
            values, cfg, link_pressure=True, paired_capillary=paired_capillary
        )[4]
        values[:19] = eq - 1.5 * w * np.einsum("id,d...->i...", C, accel)
    return values


def physical(values, cfg, *, paired_capillary=False):
    """Decode the phase fraction, physical pressure and force-corrected velocity."""
    a, P, _, _, _, u = macroscopic(
        values, cfg, link_pressure=True, paired_capillary=paired_capillary
    )
    return a, (1 / cfg.ratio + (1 - 1 / cfg.ratio) * a) * P / 3, u


@lru_cache(maxsize=2)
def compiled(shape, cfg, scheme, generic=False):
    """Cache a fixed circuit across initial fields and pressure offsets."""
    return build(
        shape,
        cfg,
        48,
        pressure_transport="balanced",
        phase_momentum=scheme,
        share_faces=not generic,
        recycle_workspace=not generic,
        compact_arithmetic=not generic,
    )


def trace(values, cfg, steps, *, scheme="donor", exact_steps=(), reverse=False):
    """Feed each output bank directly to the next timestep and audit read-only observations."""
    ticks = quantize(values, 48)
    t = compiled(tuple(values.shape[1:]), cfg, scheme)
    regs = t.bits(steps)
    t.initialize(regs, ticks)
    prep = int(np.bitwise_count(regs[: t.bank]).sum())
    floating = ticks / t.S
    total = int(ticks[19:].sum())
    worst = np.zeros(2)
    observations = []
    checked = 0
    for i in range(steps):
        if i + 1 in exact_steps:
            expected, _ = block_reference(compiled(t.shape, cfg, scheme, True), ticks)
        t.advance(regs, i)
        ticks = t.read(regs, i + 1)
        if i + 1 in exact_steps:
            np.testing.assert_array_equal(ticks, expected)
            checked += ticks.size
        actual = ticks / t.S
        floating, _ = advance(
            floating, cfg, scheme=scheme, pressure_transport="balanced"
        )
        err = abs(actual - floating)
        worst = np.maximum(worst, (err[:19].max(), err[19:].max()))
        phase = ticks[19:].sum(axis=0)
        if int(phase.sum()) != total or phase.min() < 0 or phase.max() > t.S:
            raise ArithmeticError(f"phase bounds or conservation at step {i + 1}")
        if regs[(steps + 1) * t.bank :].any():
            raise ArithmeticError("temporary workspace")
        observations.append(physical(actual, cfg))
    if worst.max() >= 2e-9:
        raise ArithmeticError(f"floating population error {worst}")
    if reverse:
        for i in reversed(range(steps)):
            t.advance(regs, i, inverse=True)
        np.testing.assert_array_equal(t.read(regs, 0), quantize(values, 48))
        if regs[t.bank :].any():
            raise ArithmeticError("adjoint restoration")
    r = t.resources(steps)
    return observations, dict(
        shape=list(t.shape),
        steps=steps,
        phase_momentum=scheme,
        population_words_compared_to_float=ticks.size * steps,
        population_words_compared_exactly=checked,
        max_f_h_errors=worst.tolist(),
        max_phase_mass_drift_ticks=0,
        phase_bound_violations=0,
        clean_workspace=True,
        adjoint_verified=reverse,
        basis_preparation_X=prep,
        final_population_readout_bits=r["full_output_bits"],
        history_logical_qubits=r["logical_qubits"],
        workspace_qubits=r["work_qubits"],
        gates_per_step=r["per_step"],
    )


def planar(n):
    """Measure parasitic velocity in a uniform-pressure planar interface."""
    shape = (n, 4, 4)
    cfg = Physics(sigma=0, gravity=0, xi=n / 8)
    z, _, _ = np.indices(shape) + 0.5
    a = (1 + np.tanh(2 * (z - n / 2) / cfg.xi)) / 2
    rows, data = trace(
        initial(a, 1e-5, cfg), cfg, 8, exact_steps=(1,) if n == 16 else ()
    )
    data.update(
        final_max_speed=float(np.linalg.norm(rows[-1][2], axis=0).max()),
        max_pressure_error=max(float(abs(p - 1e-5).max()) for _, p, _ in rows),
    )
    if data["final_max_speed"] > 1e-10 or data["max_pressure_error"] > 1e-11:
        raise ArithmeticError("planar pressure balance")
    return data


def moving(shape=(8, 4, 8), steps=32):
    """Check a uniform offset against a moving interface with curved phase contours."""
    cfg = Physics(xi=2, gravity=0, sigma=2.5e-6)
    z, y, x = np.indices(shape) + 0.5
    a = (1 + np.tanh(z - shape[0] / 2 + 0.2 * np.cos(2 * np.pi * y / shape[1]))) / 2
    p = 2e-6 * np.cos(np.pi * x / shape[2])
    u = 5e-4 * np.sin(np.pi * x / shape[2]) * np.sin(np.pi * z / shape[0])
    base, left = trace(
        initial(a, p, cfg, u), cfg, steps, exact_steps=(1, steps), reverse=True
    )
    shifted, right = trace(initial(a, p + 1e-5, cfg, u), cfg, steps)
    peak = np.zeros(3)
    for (al, pl, ul), (ar, pr, ur) in zip(base, shifted, strict=True):
        peak = np.maximum(
            peak, (abs(al - ar).max(), abs(pr - pl - 1e-5).max(), abs(ul - ur).max())
        )
    motion = float(abs(base[-1][0] - a).max())
    if peak.max() >= 5e-9 or motion < 1e-5:
        raise ArithmeticError("moving interface pressure gauge")
    return dict(
        original_gauge=left,
        shifted_gauge=right,
        maximum_gauge_differences=dict(
            phase=float(peak[0]),
            physical_pressure_after_offset=float(peak[1]),
            velocity=float(peak[2]),
        ),
        maximum_phase_change=motion,
    )


def impulse():
    """Enumerate actual closed links to predict a nonzero first-moment pressure impulse."""
    shape = (4, 4, 8)
    cfg = Physics(sigma=0, gravity=0, xi=2)
    z, y, x = np.indices(shape) + 0.5
    a = 0.5 * (1 + np.tanh(z - 2.2 + 0.4 * np.sin(2 * np.pi * y / 4)))
    rho = 1 / cfg.ratio + (1 - 1 / cfg.ratio) * a
    p = 2e-6 * np.cos(np.pi * x / 8) + 1e-6 * np.sin(2 * np.pi * y / 4)
    t = compiled(shape, cfg, "baseline")
    regs = t.bits(1)
    t.initialize(regs, quantize(initial(a, p, cfg), 48))
    t.advance(regs, 0)
    actual = moment(t.read(regs, 1)[:19]) / t.S
    expected = np.zeros_like(actual)
    for cell in np.ndindex(shape):
        for c, w in zip(C[1:], W[1:], strict=True):
            src = tuple(np.asarray(cell) - c[::-1])
            if all(0 <= v < n for v, n in zip(src, shape, strict=True)):
                expected[(slice(None), *cell)] += (
                    6 * w * c * (p[src] - p[cell]) / (rho[src] + rho[cell])
                )
    err = float(abs(actual - expected).max())
    if err > 1e-11 or abs(expected).max() < 1e-6:
        raise ArithmeticError("nonzero pressure impulse")
    return dict(
        cells=t.n, response_max=float(abs(actual).max()), maximum_component_error=err
    )


def droplet(n, steps, *, paired_capillary=False, pressure_initialization="zero"):
    """Measure Laplace pressure and spurious motion for a spherical interface.

    The initialization is explicit because a zero-pressure start measures a
    startup transient, not a stationary Laplace equilibrium. ``laplace_step``
    initializes a sharp pressure jump, while ``diffuse_phase`` scales it with
    the phase fraction. This remains a classical diagnostic of the physical
    reference operator.
    """
    if not isinstance(n, int) or n < 16 or steps < 1:
        raise ValueError("droplet diagnostics require grid n >= 16 and positive steps")
    cfg = Physics(
        sigma=2.5e-6 * n / 16, gravity=0, xi=n / 8, nu_liquid=0.00125 * n / 16
    )
    shape = (n,) * 3
    radius = n / 4
    r = np.sqrt(np.sum((np.indices(shape) + 0.5 - n / 2) ** 2, axis=0))
    a = (1 - np.tanh(2 * (r - radius) / cfg.xi)) / 2
    if pressure_initialization == "zero":
        pressure = np.zeros_like(a)
    elif pressure_initialization == "laplace_step":
        pressure = np.where(r < radius, 2 * cfg.sigma / radius, 0.0)
    elif pressure_initialization == "diffuse_phase":
        pressure = 2 * cfg.sigma / radius * a
    else:
        raise ValueError("unknown droplet pressure initialization")
    values = initial(a, pressure, cfg, paired_capillary=paired_capillary)
    inside = r <= radius / 2
    outside = (r >= radius + 2 * cfg.xi) & (r <= n * 0.55)
    target = 2 * cfg.sigma / radius
    if inside.sum() < 8 or outside.sum() < 8:
        raise ValueError("droplet pressure sampling masks must both contain cells")
    ratios = []
    speeds = []
    for _ in range(steps):
        values, _ = advance(
            values,
            cfg,
            pressure_transport="balanced",
            paired_capillary=paired_capillary,
        )
        alpha, p, u = physical(values, cfg, paired_capillary=paired_capillary)
        if (
            not np.isfinite(values).all()
            or alpha.min() < -1e-12
            or alpha.max() > 1 + 1e-12
        ):
            raise ArithmeticError("unbounded droplet screen")
        ratios.append(float((p[inside].mean() - p[outside].mean()) / target))
        speeds.append(float(np.linalg.norm(u, axis=0).max()))
    start = steps * 3 // 4
    return dict(
        grid=n,
        steps=steps,
        radius=radius,
        xi=cfg.xi,
        pressure_initialization=pressure_initialization,
        inside_pressure_cells=int(inside.sum()),
        outside_pressure_cells=int(outside.sum()),
        target=target,
        relative_time_window=[start + 1, steps],
        late_jump_over_laplace_mean=float(np.mean(ratios[start:])),
        late_jump_relative_mean_error=float(np.mean(ratios[start:]) - 1),
        late_jump_over_laplace_range=float(np.ptp(ratios[start:])),
        late_peak_speed=max(speeds[start:]),
        final_jump_over_laplace=ratios[-1],
    )


def study():
    """Test stable pressure transport on a finite lattice and screen curved interfaces."""
    rests = [planar(n) for n in (16, 32, 64)]
    return dict(
        status="passed",
        precision=48,
        density_ratio=Physics().ratio,
        pressure_impulse=impulse(),
        planar=rests,
        moving=moving(),
        droplet_float_screen=[droplet(16, 96), droplet(32, 192)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    dest = parser.parse_args().output
    write_status(dest, {"status": "running"})
    try:
        data = study()
    except BaseException as exc:
        write_status(dest, {"status": "failed", "error": repr(exc)})
        raise
    write_status(dest, data)
