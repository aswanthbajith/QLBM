"""Regression guards for the connected mass-current correction and compact compiler."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from milestone38.dam_break import benchmark, run
from milestone38.integer_check import block_reference
from milestone38.reference import C, step
from milestone38.validation import fixture
from phase_flux_momentum.acceptance import verify
from phase_flux_momentum.interventions import pair
from phase_flux_momentum.reference import advance, moment

from qlbm.multiphase import Physics, build, evolve, quantize
from qlbm.multiphase.gates import rounded_shift
from qlbm.multiphase.kernels.polynomial import InterfacePolynomial
from qlbm.multiphase.network import Route, Tape
from qlbm.multiphase.phase_momentum import _lift


def test_manufactured_perturbation():
    old, new = (pair(name, 998 / 1.2, True) for name in ("baseline", "donor"))
    assert new["phase_cells_changed"] == old["phase_cells_changed"] == 2
    assert new["phase_sum_difference_ticks"] == 0
    assert abs(new["physical_momentum_difference"]) < 1e-11


@pytest.mark.parametrize("fixture_name", ["moving", "random", "limiter"])
@pytest.mark.parametrize("scheme", ["centered", "donor"])
def test_exact_compact_equivalence(fixture_name, scheme):
    shape = (2, 4, 4)
    cfg = Physics(gravity=0)
    values = fixture(fixture_name, shape)
    generic = build(shape, cfg, 48, phase_momentum=scheme)
    compact = build(
        shape,
        cfg,
        48,
        phase_momentum=scheme,
        share_faces=True,
        recycle_workspace=True,
        compact_arithmetic=True,
    )
    ticks = quantize(values, 48)
    state = compact.bits(2)
    compact.initialize(state, ticks)
    initial = state.copy()
    float_ref = ticks / (1 << 48)
    for n in range(2):
        ticks, flag = block_reference(generic, ticks)
        if n == 0:
            assert flag == (fixture_name == "limiter")
        compact.advance(state, n)
        actual = compact.read(state, n + 1)
        np.testing.assert_array_equal(actual, ticks)
        float_ref, _ = advance(float_ref, cfg, scheme=scheme)
        np.testing.assert_allclose(actual / compact.S, float_ref, rtol=0, atol=2e-11)
    assert not state[3 * compact.bank :].any()
    for n in (1, 0):
        compact.advance(state, n, inverse=True)
    np.testing.assert_array_equal(state, initial)


def test_dirty_target_and_hermite_moments():
    shape = (8, 8, 8)
    rng = np.random.default_rng(470)
    ticks = rng.integers(-97, 98, (3, *shape))
    t = Tape(shape, 48, compact_arithmetic=True)
    projected = _lift(t, t.inputs[:3])
    # Read the lift itself before the final streaming layer.
    for field, dst in zip(projected, t.outputs):
        t.post.append(Route(np.array(t.fit(field, t.pw)), np.array(dst)))
    z = t.bits(1)
    fields = np.zeros((26, *shape), np.int64)
    fields[:3] = ticks
    t.initialize(z, fields)
    layout = t.pair_layout(2, 0, 1)
    for block in t.ops:
        block.apply(z, layout, False, t.last_mask)
    for copy in t.post:
        copy.apply(z, layout, False, t.last_mask)
    out = t.read(z, 1)[:19]
    np.testing.assert_array_equal(out.sum(axis=0), np.zeros(shape))
    np.testing.assert_array_equal(moment(out), ticks)
    second = np.einsum("ia,ib,i...->ab...", C, C, out)
    assert np.abs(second).max() <= 1
    for d in range(3):
        for e in range(d):
            assert not np.any(second[d, e])
    t = build((2, 2, 2), Physics(), 32, phase_momentum="donor", compact_arithmetic=True)
    z = t.bits(1)
    t.initialize(z, quantize(fixture("random", t.shape), 32))
    z[t.bank : 2 * t.bank, 0] = rng.integers(0, 256, t.bank, dtype=np.uint64)
    before = z.copy()
    t.advance(z, 0)
    t.advance(z, 0, inverse=True)
    np.testing.assert_array_equal(z, before)


def test_zero_density_contrast_and_default():
    cfg = Physics(ratio=1, gravity=0)
    old = build((2, 2, 2), cfg, 40)
    donor = build(old.shape, cfg, 40, phase_momentum="donor")
    assert old.resources() == donor.resources()
    values = fixture("moving", old.shape)
    np.testing.assert_array_equal(
        evolve(values, 2, cfg, 40), evolve(values, 2, cfg, 40, phase_momentum="donor")
    )
    for name in ("baseline", "centered", "donor"):
        ref, _ = advance(values, cfg, scheme=name)
        np.testing.assert_array_equal(ref, step(values, cfg)[0])
    with pytest.raises(ValueError, match="phase momentum"):
        build(old.shape, cfg, 40, phase_momentum="invalid")


def test_public_readout_continuity():
    shape = (2, 4, 4)
    cfg = Physics(gravity=0)
    fields = fixture("random", shape)
    kw = dict(
        config=cfg,
        k=48,
        phase_momentum="donor",
        compact_arithmetic=True,
        storage="budgeted",
        share_faces=True,
        recycle_workspace=True,
    )
    sites = np.flatnonzero(np.indices(shape)[2].ravel() >= 2)
    mass = [evolve(fields, n, region_sites=sites, **kw) for n in (2, 3)]
    flux = evolve(fields, 3, flux_plane=("x", 1), **kw)
    assert mass[1] - mass[0] == flux
    out = evolve(fields, 3, **kw)
    assert (
        int(
            np.rint(out[19:] * (1 << 48))
            .astype(np.int64)
            .reshape(7, -1)[:, sites]
            .sum()
        )
        == mass[-1]
    )


def test_shifts_and_thin_interface_polynomial():
    checked = 0
    for w in range(3, 10):
        a = np.arange(-(1 << (w - 1)), 1 << (w - 1))
        for s in range(1, w):
            np.testing.assert_array_equal(
                rounded_shift(w, w - 1, s).evaluate(a[:, None])[:, 0],
                (a + (1 << (s - 1))) // (1 << s),
            )
            checked += len(a)
    assert checked == 7168
    k = 48
    S = 1 << k
    c = InterfacePolynomial(k, 1.0, compact=None, lap_den=6)
    values = np.array(
        [
            [a, l]
            for a in (-1, 0, S // 8, S // 2, 7 * S // 8, S, S + 1)
            for l in (-30 * S, 0, 30 * S)
        ],
        dtype=np.int64,
    )
    assert c.compact
    np.testing.assert_array_equal(c.evaluate(values), c.reference(values))


def test_checkpoint_modes_and_stale_validation(tmp_path):
    params = dict(
        shape=(2, 2, 4),
        steps=3,
        k=48,
        share_faces=True,
        recycle_workspace=True,
        phase_momentum="donor",
    )

    def stop(n, *_):
        if n == 2:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        benchmark(**params, checkpoint_dir=tmp_path, checkpoint_every=1, progress=stop)
    for change in (dict(phase_momentum="centered"), dict(compact_arithmetic=True)):
        with pytest.raises(ValueError, match="configuration"):
            benchmark(**(params | change), checkpoint_dir=tmp_path, resume=True)
    out = benchmark(
        **params, checkpoint_dir=tmp_path, resume=True, archive=tmp_path / "resumed.npz"
    )
    assert out["numerical_pass"]
    destination = tmp_path / "complete"
    destination.mkdir()
    run(
        SimpleNamespace(
            output=destination,
            shape=params["shape"],
            steps=3,
            bits=48,
            share_faces=True,
            recycle_workspace=True,
            resume=False,
            checkpoint_every=1,
            phase_momentum="donor",
        )
    )
    good = verify(destination, expected_shape=params["shape"], expected_steps=3)
    assert good["status"] == "passed"
    with (
        np.load(tmp_path / "resumed.npz") as a,
        np.load(destination / "fields.npz") as b,
    ):
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    with np.load(destination / "fields.npz") as b:
        changed = {key: b[key] for key in b.files}
    changed["velocity"][0, 0, 0, 0, 0] += 0.0001
    np.savez(destination / "fields.npz", **changed)
    with pytest.raises(ValueError, match="saved macro"):
        verify(destination, expected_shape=params["shape"], expected_steps=3)
    report = destination / "report.json"
    data = json.loads(report.read_text())
    data["status"] = "failed"
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="did not complete"):
        verify(destination, expected_shape=params["shape"], expected_steps=3)
