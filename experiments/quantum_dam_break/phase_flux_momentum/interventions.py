"""Repeat the parent phase-current intervention and independently close the wall budget."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from milestone27.solver import ThreeDDamBreak
from milestone38.dam_break import write_status
from milestone38.integer_check import block_reference
from milestone38.reference import C, V, W
from milestone38.validation import fixture

from qlbm.multiphase import Physics, build, quantize

from .reference import advance, balance, moment


def distributions(alpha, ux):
    cu = C[:, 0, None, None, None] * ux
    f = W[:, None, None, None] * (3 * cu + 4.5 * cu**2 - 1.5 * ux**2)
    h = V[:, None, None, None] * alpha * (1 + 4 * cu[:7])
    return np.concatenate((f, h))


def totals(values, host):
    a, rho, _, _, _, u, _, _ = host.decode(values[:19], values[19:])
    return np.array([(rho * moment(values[:19])[0]).sum(), (rho * u[0]).sum()])


def evaluate(t, cfg, values, scheme):
    ticks = quantize(values, t.k)
    reg = t.bits(1)
    t.initialize(reg, ticks)
    before = reg.copy()
    t.advance(reg, 0)
    evolved = t.read(reg, 1)
    assert not reg[2 * t.bank :].any()
    t.advance(reg, 0, inverse=True)
    np.testing.assert_array_equal(reg, before)
    expected, flag = block_reference(t, ticks)
    np.testing.assert_array_equal(evolved, expected)
    start = ticks / t.S
    result, hits, info = advance(start, cfg, scheme=scheme, diagnostics=True)
    out = evolved / t.S
    error = float(np.max(abs(out - result)))
    assert error < 1e-12
    local = float(np.max(abs(info["rho_new"] * moment(out[:19]) - info["target"])))
    budget = balance(start, out, info)
    if scheme != "baseline":
        assert local < 1e-12
        assert np.max(np.abs(budget["closure_error"])) < 1e-11
    assert int(ticks[19:].sum(dtype=object)) == int(evolved[19:].sum(dtype=object))
    return (
        ticks,
        evolved,
        result,
        dict(
            limiter=flag,
            limited_faces=hits,
            max_population_error=error,
            max_local_target_error=local,
            budget=budget,
        ),
    )


def pair(scheme, ratio, shear):
    cfg = Physics(gravity=0, sigma=0, ratio=ratio)
    shape = (8, 8, 8)
    z = np.indices(shape)[0]
    alpha = 0.5 + 0.3 * np.tanh((z - 3.5) / 1.5)
    ux = 0.01 * (z - 3.5) / 4 if shear else np.full(shape, 0.01)
    t = build(
        shape, cfg, 48, share_faces=True, recycle_workspace=True, phase_momentum=scheme
    )
    host = ThreeDDamBreak(shape=shape, **asdict(cfg))
    records = []
    for bump in (-1 / 256, 1 / 256):
        v = distributions(alpha, ux)
        v[24, 3, 3, 3] += bump
        v[19, 3, 3, 3] -= bump
        records.append(evaluate(t, cfg, v, scheme))
    (a, b, c, diag0), (x, y, z, diag1) = records
    np.testing.assert_array_equal(a[:19], x[:19])
    np.testing.assert_array_equal(a[19:].sum(axis=0), x[19:].sum(axis=0))
    difference = totals(y / t.S, host) - totals(b / t.S, host)
    independent = totals(z, host) - totals(c, host)
    np.testing.assert_allclose(difference, independent, rtol=0, atol=1e-12)
    if shear and ratio > 1:
        if scheme == "baseline":
            assert abs(difference[0]) > 1e-7 and np.array_equal(y[:19], b[:19])
        else:
            assert abs(difference[0]) < 1e-12 and np.any(y[:19] != b[:19])
    net_phase = (y[19:] - b[19:]).sum(axis=0)
    return dict(
        scheme=scheme,
        density_ratio=ratio,
        shear=shear,
        phase_sum_difference_ticks=int(net_phase.sum(dtype=object)),
        phase_cells_changed=int(np.count_nonzero(net_phase)),
        max_phase_difference=float(abs(net_phase).max() / t.S),
        hydro_words_changed=int(np.count_nonzero(y[:19] - b[:19])),
        raw_momentum_difference=float(difference[0]),
        physical_momentum_difference=float(difference[1]),
        float_momentum_differences=independent.tolist(),
        cases=[diag0, diag1],
    )


def study():
    comparisons = [pair(s, 998 / 1.2, True) for s in ("baseline", "centered", "donor")]
    controls = [pair("donor", 998 / 1.2, False), pair("donor", 1.0, True)]
    cfg = Physics()
    t = build(
        (4, 4, 4),
        cfg,
        48,
        share_faces=True,
        recycle_workspace=True,
        phase_momentum="donor",
    )
    extra = {
        name: evaluate(t, cfg, fixture(name), "donor")[3]
        for name in ("random", "limiter")
    }
    assert extra["limiter"]["limiter"]
    assert max(map(abs, extra["random"]["budget"]["advective_residual"])) > 1e-5
    return dict(
        status="completed",
        comparisons=comparisons,
        controls=controls,
        additional_states=extra,
        exact_words_compared=10 * 512 * 26 + 2 * 64 * 26,
        pair_perturbation="Move +/-1/256 from h0 into h(+z) at site (3,3,3), keeping alpha and f identical.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    p = parser.parse_args().report
    write_status(p, {"status": "running"})
    try:
        result = study()
    except BaseException as exc:
        write_status(p, {"status": "failed", "reason": repr(exc)})
        raise
    write_status(p, result)
