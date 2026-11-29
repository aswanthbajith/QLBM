"""One-step continuum shear transmission on a diffuse planar interface.

Coordinates s=z/N, diffusive scaling dt=N**-2, dimensionless speed U=N*u_lu.
All six solver walls remain closed. We read the central line before wall signals
can arrive there. Initial kinetic stress is the first Chapman--Enskog shear term.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from milestone27.solver import ThreeDDamBreak
from milestone38.dam_break import write_status
from milestone38.reference import C, V, W

from qlbm.multiphase import Physics, build, quantize

from .interventions import distributions
from .reference import advance


def profile(s, cfg, n, kind):
    xi = cfg.xi / n

    def phase(x):
        return 0.5 * (1 + np.tanh(2 * (x - 0.5) / xi))

    def viscosity(x):
        return cfg.nu_liquid * (1 / cfg.mu_ratio + (1 - 1 / cfg.mu_ratio) * phase(x))

    a = phase(s)
    rho = 1 / cfg.ratio + (1 - 1 / cfg.ratio) * a
    mu = viscosity(s)
    dmu = cfg.nu_liquid * (1 - 1 / cfg.mu_ratio) * 4 / xi * a * (1 - a)
    amplitude = 0.04
    if kind == "constant_traction":
        pts, wts = np.polynomial.legendre.leggauss(96)

        def resistance(end):
            return (
                end
                / 2
                * np.sum(
                    wts / viscosity(np.asarray(end)[..., None] * (pts + 1) / 2), axis=-1
                )
            )

        traction = amplitude / resistance(1.0)
        U = traction * resistance(s)
        derivative = traction / mu
        curvature = -derivative * dmu / mu
    elif kind == "sinusoidal":
        U = amplitude * np.sin(2 * np.pi * s)
        derivative = 2 * np.pi * amplitude * np.cos(2 * np.pi * s)
        curvature = -((2 * np.pi) ** 2) * U
    else:
        raise ValueError(kind)
    return a, rho, mu, dmu, U, derivative, curvature


def run(n, kind, ratio, mu_ratio, scheme, preparation="chapman_enskog"):
    cfg = Physics(
        ratio=ratio, mu_ratio=mu_ratio, nu_liquid=0.01, xi=n / 8, gravity=0, sigma=0
    )
    shape = (n, 16, 16)
    s = (np.arange(n) + 0.5) / n
    a, rho, mu, dmu, U, dU, d2U = profile(s, cfg, n, kind)
    tau = 0.5 + 3 * mu / rho

    def field(line):
        return np.broadcast_to(line[:, None, None], shape)

    alpha, ux = field(a), field(U / n)
    v = distributions(alpha, ux)
    # h_eq - S/2 prepares a stationary planar profile to leading order.
    S = 4 / cfg.xi * alpha * (1 - alpha) * V[5]
    v[24] -= S / 2
    v[25] += S / 2
    if preparation == "balanced_faces":
        # Invert the linear phase collision on the two normal populations.
        # Interior postcollision +/- partners then agree across each face.
        # Put their residual in h0 to keep exactly the same input fraction.
        z = np.arange(n)
        omega = 1 / cfg.tau_phase
        equilibrium = V[5] * alpha
        for direction, sign in ((24, 1), (25, -1)):
            partner = alpha[np.clip(z + sign, 0, n - 1)]
            desired = V[5] * (alpha + partner) / 2
            outgoing = (desired - omega * equilibrium - (1 - omega / 2) * sign * S) / (
                1 - omega
            )
            v[19] += v[direction] - outgoing
            v[direction] = outgoing
    elif preparation != "chapman_enskog":
        raise ValueError(preparation)
    czx = (C[:, 0] * C[:, 2])[:, None, None, None]
    weights = W[:, None, None, None]
    v[:19] += 9 * weights * czx * field(-tau / 3 * dU / n**2)
    wanted = np.zeros((3, *shape))
    wanted[0] = ux
    host = ThreeDDamBreak(shape=shape, **asdict(cfg))
    for _ in range(4):
        u = host.decode(v[:19], v[19:])[5]
        v[:19] += 3 * weights * np.einsum("id,d...->i...", C, wanted - u)
    ticks = quantize(v, 48)
    start = ticks / (1 << 48)
    u0 = host.decode(start[:19], start[19:])[5]
    assert abs(u0 - wanted).max() < 1e-10
    t = build(
        shape,
        cfg,
        48,
        share_faces=True,
        recycle_workspace=True,
        phase_momentum=scheme,
        compact_arithmetic=True,
    )
    reg = t.bits(1)
    t.initialize(reg, ticks)
    t.advance(reg, 0)
    out = t.read(reg, 1) / t.S
    ref, limited_faces = advance(start, cfg, scheme=scheme)
    # Read the independently evolved streamed populations on opposite sides.
    qz = ref[24, 1:, 8, 8] - ref[25, :-1, 8, 8]
    advz = 0.5 * (
        (start[19:].sum(axis=0) * u0[2])[1:, 8, 8]
        + (start[19:].sum(axis=0) * u0[2])[:-1, 8, 8]
    )
    face_pos = np.arange(1, n) / n
    q_extra = float(abs((qz - advz)[(face_pos >= 0.25) & (face_pos <= 0.75)]).max())

    population_error = float(abs(out - ref).max())
    assert population_error < 2e-12 and not reg[2 * t.bank :].any()
    decoded = host.decode(out[:19], out[19:])
    u1 = decoded[5]
    select = (s >= 0.25) & (s <= 0.75)
    ux_increment = (u1[0, :, 8, 8] - u0[0, :, 8, 8]) * n**3
    expected = (mu * d2U + dmu * dU) / rho
    scale = np.linalg.norm(((abs(mu * d2U) + abs(dmu * dU)) / rho)[select])
    acceleration_error = float(
        np.linalg.norm((ux_increment - expected)[select]) / scale
    )
    # Convert the nonequilibrium second moment back to physical shear stress.
    diag_rho = decoded[1][:, 8, 8]
    diag_tau = 0.5 + 3 * decoded[3][:, 8, 8]
    pixz = (czx * out[:19]).sum(axis=0)[:, 8, 8] - u1[0, :, 8, 8] * u1[2, :, 8, 8]
    stress = -(1 - 0.5 / diag_tau) * diag_rho * pixz * n**2
    expected_stress = mu * dU
    stress_error = float(
        np.linalg.norm((stress - expected_stress)[select])
        / np.linalg.norm(expected_stress[select])
    )
    return dict(
        n=n,
        scheme=scheme,
        profile=kind,
        ratio=ratio,
        mu_ratio=mu_ratio,
        initial_phase_preparation=preparation,
        peak_interior_excess_normal_phase_flux=q_extra,
        globally_limited_faces=limited_faces,
        population_error=population_error,
        acceleration_normalized_l2=acceleration_error,
        stress_relative_l2=stress_error,
        max_speed_initial_error=float(abs(u0 - wanted).max()),
        center_stress=float(stress[n // 2]),
        target_center_stress=float(expected_stress[n // 2]),
    )


def study():
    records = []
    for kind, ratio, mur, scheme, prep in (
        ("sinusoidal", 1.0, 1.0, "donor", "chapman_enskog"),
        ("sinusoidal", 998 / 1.2, 0.001 / 0.000018, "donor", "chapman_enskog"),
        ("constant_traction", 998 / 1.2, 0.001 / 0.000018, "donor", "chapman_enskog"),
        (
            "constant_traction",
            998 / 1.2,
            0.001 / 0.000018,
            "baseline",
            "chapman_enskog",
        ),
        ("constant_traction", 998 / 1.2, 0.001 / 0.000018, "donor", "balanced_faces"),
        (
            "constant_traction",
            998 / 1.2,
            0.001 / 0.000018,
            "baseline",
            "balanced_faces",
        ),
    ):
        levels = [run(n, kind, ratio, mur, scheme, prep) for n in (8, 16, 32, 64)]
        orders = {
            name: np.log2(
                [a[name] / b[name] for a, b in zip(levels[:-1], levels[1:])]
            ).tolist()
            for name in ("acceleration_normalized_l2", "stress_relative_l2")
        }
        records.append(dict(levels=levels, observed_orders=orders))
    return dict(
        status="completed",
        normal_coordinate="z/N",
        scaling="dt=1/N^2, velocity_lu=U/N",
        measurement="central x=y=8, 1/4 <= (z+.5)/N <= 3/4",
        records=records,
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
