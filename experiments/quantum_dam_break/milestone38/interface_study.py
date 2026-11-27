"""Read existing interfacial-force wires on manufactured planar interface data."""

import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np

from .dam_break import write_status
from .network import unpack
from .reference import C, V, W
from .solver import quantize
from .step import Physics, build


def force_wires(program, ticks):
    """Offline probe; reverse the same operations and verify the initial bits."""
    z = program.bits(1)
    program.initialize(z, ticks)
    before = z.copy()
    layout = program.pair_layout(2, 0, 1)
    for op in program.ops:
        op.apply(z, layout, False, program.last_mask)

    def probe(words):
        return (
            np.stack(
                [
                    unpack(z[layout[list(word)]], program.n).reshape(program.shape)
                    for word in words
                ]
            )
            / program.S
        )

    cap, visc = (
        probe(program.capillary_acceleration),
        probe(program.viscous_acceleration),
    )
    for op in reversed(program.ops):
        op.apply(z, layout, True, program.last_mask)
    np.testing.assert_array_equal(z, before)
    return cap, visc


def case(n):
    xi_physical = 0.25
    cfg = Physics(xi=n * xi_physical, sigma=5e-6, gravity=0)
    z = (np.arange(n) + 0.5) / n
    logistic_rate = 4 / xi_physical
    a = 1 / (1 + np.exp(-logistic_rate * (z - 0.5)))
    rho = a + (1 - a) / cfg.ratio
    liquid = cfg.nu_liquid
    gas = liquid / cfg.mu_ratio

    # Integral of 1/mu for the logistic phase profile, up to an additive constant.
    def primitive(x):
        s = logistic_rate * (x - 0.5)
        return (
            s / gas
            + (1 / liquid - 1 / gas) * np.logaddexp(np.log(gas), np.log(liquid) + s)
        ) / logistic_rate

    traction = 0.02 / (primitive(1) - primitive(0))
    u = traction * (primitive(z) - primitive(0))
    active = (z >= 0.125) & (z <= 0.875)
    shape = (n, 2, 2)
    field = np.broadcast_to(a[:, None, None], shape)

    def populations(velocity):
        vel = np.broadcast_to(velocity[:, None, None], shape)
        cu = C[:, 0, None, None, None] * vel
        f = W[:, None, None, None] * (3 * cu + 4.5 * cu**2 - 1.5 * vel**2)
        h = V[:, None, None, None] * field * (1 + 4 * cu[:7])
        return quantize(np.concatenate((f, h)), 48)

    cap, _ = force_wires(build(shape, cfg), populations(np.zeros(n)))
    _, visc = force_wires(build(shape, replace(cfg, sigma=0)), populations(u))

    # The z-invariant transverse planes collapse the D3Q19 stencil to central differences.
    al, ar = np.pad(a, 1, mode="edge")[:-2], np.pad(a, 1, mode="edge")[2:]
    rl, rr = np.pad(rho, 1, mode="edge")[:-2], np.pad(rho, 1, mode="edge")[2:]
    ul, ur = np.pad(u, 1, mode="edge")[:-2], np.pad(u, 1, mode="edge")[2:]
    chemical = 48 * cfg.sigma / cfg.xi * a * (a - 1) * (
        a - 0.5
    ) - 1.5 * cfg.sigma * cfg.xi * (ar - 2 * a + al)
    discrete_cap = chemical * (ar - al) / (2 * rho)
    discrete_visc = (
        ((gas + (liquid - gas) * a) / rho)
        * ((ur - ul) / 2)
        * ((rr - rho) / (rr + rho) - (rl - rho) / (rl + rho))
    )
    cap_error = float(np.abs(cap[2] - discrete_cap[:, None, None]).max())
    visc_error = float(np.abs(visc[0] - discrete_visc[:, None, None]).max())
    transverse = max(float(np.abs(cap[:2]).max()), float(np.abs(visc[1:]).max()))
    if max(cap_error, visc_error, transverse) > 1e-10:
        raise AssertionError((n, cap_error, visc_error, transverse))
    scaled_force = n * n * cap[2, :, 0, 0] / cfg.sigma
    # In physical coordinates mu du/dz = traction, so the correction to the
    # acceleration is traction * (d rho/dz)/rho^2. Lattice derivatives add n^-2.
    exact_visc = traction * (1 - 1 / cfg.ratio) * logistic_rate * a * (1 - a) / rho**2
    scaled_visc = n * n * visc[0, :, 0, 0]
    relative = float(
        np.linalg.norm((scaled_visc - exact_visc)[active])
        / np.linalg.norm(exact_visc[active])
    )
    return dict(
        normal_cells=n,
        interface_width_in_cells=cfg.xi,
        measured_interior_points=int(active.sum()),
        gate_vs_discrete_capillary_max_abs=cap_error,
        gate_vs_discrete_viscous_max_abs=visc_error,
        forbidden_transverse_max_abs=transverse,
        planar_capillary_scaled_rms=float(np.sqrt(np.mean(scaled_force[active] ** 2))),
        viscous_correction_relative_l2=relative,
        analytical_constant_traction=traction,
    )


def study():
    records = [case(n) for n in (8, 16, 32)]
    for i in range(1, len(records)):
        for key in ("planar_capillary_scaled_rms", "viscous_correction_relative_l2"):
            records[i][key + "_observed_order"] = float(
                np.log2(records[i - 1][key] / records[i][key])
            )
    return dict(
        numerical_pass=True,
        case="manufactured planar equilibrium and constant-traction shear",
        interior_z=[0.125, 0.875],
        dimensionless_width=0.25,
        records=records,
        scope="spatial consistency of two force terms on prepared fields; evolving stress transmission and dam-break grid convergence remain open",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", required=True, type=Path)
    args = cli.parse_args()
    write_status(args.report, study())
