"""Verify the actual limited D3Q7 transport against half-domain mass changes."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from qlbm.multiphase import PhasePlaneFlux, Physics, build, quantize
from milestone38.validation import fixture
from milestone38.reference import step
from milestone38.integer_check import block_reference
from milestone38.dam_break import initial_conditions, write_status


def check_case(name, n):
    cfg = Physics(gravity=0)
    shape = (4, 4, 4)
    t = build(shape, cfg, 48, share_faces=True, recycle_workspace=True)
    old = build(shape, cfg, 48)
    exact = quantize(fixture(name, shape), 48)
    classical = exact / t.S
    z = t.bits(n)
    t.initialize(z, exact)
    planes = [
        (d, u, PhasePlaneFlux(shape, t.k, axis, u))
        for d, axis in enumerate(("z", "y", "x"))
        for u in range(shape[d] - 1)
    ]
    flags, maxerr, samples = [], 0.0, []
    area = np.indices(shape)
    for i in range(n):
        previous = exact[19:].sum(axis=0)
        before = classical[19:].sum(axis=0)
        exact, flag = block_reference(old, exact)
        flags.append(flag)
        classical, _ = step(classical, cfg)
        t.advance(z, i)
        bank = z[(i + 1) * t.bank : (i + 2) * t.bank]
        for d, cut, flux in planes:
            out = np.zeros(flux.extra, np.uint8)
            flux.apply(bank, out)
            val = flux.decode(out)
            if out[flux.width :].any():
                raise ValueError("nonzero flux carry")
            hi = area[d] > cut
            wanted = int((exact[19:].sum(axis=0)[hi] - previous[hi]).sum(dtype=object))
            if val != wanted:
                raise ValueError((name, i, d, cut, val, wanted))
            reference = (classical[19:].sum(axis=0)[hi] - before[hi]).sum()
            maxerr = max(maxerr, abs(val / t.S - reference))
            samples.append(val)
            flux.apply(bank, out, inverse=True)
            if out.any():
                raise ValueError("flux adjoint failed")
        np.testing.assert_array_equal(t.read(z, i + 1), exact)
    if maxerr > 1e-8:
        raise ValueError("floating-point mass balance differs")
    if name == "limiter" and not any(flags):
        raise ValueError("fixture did not activate limiting")
    return dict(
        case=name,
        shape_zyx=shape,
        steps=n,
        cuts_per_step=len(planes),
        flux_evaluations=len(samples),
        exact_balance_disagreements=0,
        positive=sum(v > 0 for v in samples),
        negative=sum(v < 0 for v in samples),
        zero=sum(v == 0 for v in samples),
        limiter_active_steps=sum(flags),
        max_absolute_error_against_float=maxerr,
        inverse_cleared_all_flux_wires=True,
    )


def full_step():
    shape = (16, 16, 32)
    cfg = Physics(nu_liquid=2.682408846068862e-6, sigma=4.971410711330917e-6)
    raw, offset, _ = initial_conditions(shape, cfg)
    t = build(shape, cfg, 48, offset, share_faces=True, recycle_workspace=True)
    x = quantize(raw, 48)
    bank = t.bits(1)
    t.initialize(bank, x)
    t.advance(bank, 0)
    y = t.read(bank, 1)
    data = []
    for axis, cut in (("x", 11), ("y", 6), ("z", 5)):
        flux = PhasePlaneFlux(shape, 48, axis, cut)
        out = np.zeros(flux.extra, np.uint8)
        flux.apply(bank[t.bank : 2 * t.bank], out)
        delta = (y[19:] - x[19:]).sum(axis=0)
        region = np.indices(shape)[("z", "y", "x").index(axis)] > cut
        wanted = int(delta[region].sum(dtype=object))
        val = flux.decode(out)
        if val != wanted:
            raise ArithmeticError((axis, val, wanted))
        data.append(dict(axis=axis, cut=cut, ticks=val, cost=flux.resources()))
    return data


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = [check_case("moving", 8), check_case("random", 8), check_case("limiter", 4)]
    write_status(
        args.output,
        dict(
            status="completed",
            cases=rows,
            production_first_step=full_step(),
            interpretation="Measured signed flux of the final streaming interval. Flux diagnostics preserve the input, fluid dynamics and the limiter. Momentum flux requires a constitutive choice.",
        ),
    )
