"""Manufactured transport of a smooth tangential velocity by one phase kinetic current."""

import argparse
from pathlib import Path

import numpy as np
from milestone38.dam_break import write_status

from qlbm.multiphase import Physics, build, quantize

from .interventions import distributions
from .reference import advance, moment


def sample(n, scheme, gates):
    shape = (n, 8, 8)
    coord = (np.indices(shape)[0] + 0.5) / n
    amplitude = 0.004
    u = 0.006 + amplitude * np.sin(2 * np.pi * coord)
    cfg = Physics(gravity=0, sigma=0)
    alpha = np.full(shape, 0.5)
    rho = (1 + 1 / cfg.ratio) / 2
    bump = 1 / 256
    extra = (1 - 1 / cfg.ratio) * (1 - 1 / cfg.tau_phase) * bump
    t = (
        build(
            shape,
            cfg,
            48,
            share_faces=True,
            recycle_workspace=True,
            phase_momentum=scheme,
        )
        if gates
        else None
    )
    samples = []
    gate_errors = []
    for change in (0, bump):
        v = distributions(alpha, u)
        v[19] -= change
        v[24] += change
        ticks = quantize(v, 48)
        ref, _ = advance(ticks / (1 << 48), cfg, scheme=scheme)
        if t is None:
            out = ref
        else:
            bits = t.bits(1)
            t.initialize(bits, ticks)
            t.advance(bits, 0)
            out = t.read(bits, 1) / t.S
            gate_errors.append(float(abs(out - ref).max()))
            assert gate_errors[-1] < 5e-13 and not bits[2 * t.bank :].any()
        samples.append(moment(out[:19])[0, :, 4, 4])
    s = coord[:, 4, 4]
    interior = (s >= 0.25) & (s <= 0.75)
    actual = -rho * n * (samples[1] - samples[0]) / extra
    exact = amplitude * 2 * np.pi * np.cos(2 * np.pi * s)
    relative = float(
        np.linalg.norm((actual - exact)[interior]) / np.linalg.norm(exact[interior])
    )
    return dict(
        n=n,
        relative_l2_derivative_error=relative,
        gates=gates,
        max_gate_float_error=max(gate_errors, default=None),
    )


def study():
    output = {}
    for scheme in ("centered", "donor"):
        data = [sample(n, scheme, True) for n in (8, 16, 32, 64)]
        errors = [d["relative_l2_derivative_error"] for d in data]
        orders = np.log2(np.asarray(errors[:-1]) / errors[1:])
        if errors[-1] >= errors[0] or orders[-1] < (
            1.8 if scheme == "centered" else 0.8
        ):
            raise AssertionError((scheme, errors, orders))
        output[scheme] = dict(samples=data, observed_orders=orders.tolist())
    return dict(
        status="completed",
        isolated_operator="excess phase-current transport of smooth tangential shear",
        physical_z_domain=[0, 1],
        interior=[0.25, 0.75],
        tested_x_y=[4, 4],
        boundary_conditions="six closed walls, interior sample one step from initial state",
        schemes=output,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    path = cli.parse_args().report
    write_status(path, study())
