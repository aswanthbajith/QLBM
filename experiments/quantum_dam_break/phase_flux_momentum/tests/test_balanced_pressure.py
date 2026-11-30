"""Guards for pressure-gauge covariance, discrete forcing and integer limiter rounding."""

import numpy as np
import pytest
from milestone38.integer_check import block_reference
from phase_flux_momentum.balanced_pressure import impulse, initial, moving
from phase_flux_momentum.reference import advance
from qlbm.multiphase import Physics, build, evolve, quantize
from qlbm.multiphase.gates import divide, product
from qlbm.multiphase.network import Route, Tape
from qlbm.multiphase.step import flux_limiter


def test_pressure_impulse_and_gauge():
    """Compare both a nonzero pressure response and a uniform shift to physical predictions."""
    assert impulse()["maximum_component_error"] < 1e-11
    assert moving((4, 2, 4), 4)["original_gauge"]["adjoint_verified"]


@pytest.mark.parametrize("compact", [False, True])
def test_directed_fixed_point_rounding(compact):
    """Exhaust small words with signed arithmetic and both circuit compilations."""
    width, k = 5, 3
    u, v = np.meshgrid(np.arange(-16, 16), np.arange(-16, 16), indexing="ij")
    args = np.column_stack((u.ravel(), v.ravel()))
    expected = ((args.prod(axis=1) // 8 + 16) % 32) - 16
    np.testing.assert_array_equal(
        product(width, k, compact=compact, floor=True).evaluate(args)[:, 0], expected
    )
    args = args[args[:, 1] > 0]
    expected = np.sign(args[:, 0]) * ((abs(args[:, 0]) * 8) // args[:, 1])
    fit = (expected >= -16) & (expected < 16)
    np.testing.assert_array_equal(
        divide(width, k, truncate=True).evaluate(args[fit])[:, 0], expected[fit]
    )


def test_bounded_integer_face_fluxes_on_saturated_cells():
    """Test six competing face fluxes on saturated cells and both endpoint registers."""
    t = Tape((4, 4, 4), 48, compact_arithmetic=True)
    h = t.inputs[19:]
    limited, t.limiter_flag = flux_limiter(t, h, t.add(*h), strict=True)
    for word, dst in zip(t.inputs[:19] + limited, t.outputs, strict=True):
        t.post.append(Route(np.array(t.fit(word, t.pw)), np.array(dst)))
    rng = np.random.default_rng(23791)
    for _ in range(16):
        a = rng.choice(
            [0, 1, 4, 7, 8, t.S // 2, t.S - 8, t.S - 4, t.S - 1, t.S], size=t.shape
        )
        ticks = np.zeros((26, *t.shape), np.int64)
        ticks[20:] = rng.integers(-2048, 2049, (6, *t.shape))
        ticks[19] = a - ticks[20:].sum(axis=0)
        regs = t.bits(1)
        t.initialize(regs, ticks)
        t.advance(regs, 0)
        out = t.read(regs, 1)
        expected, active = block_reference(t, ticks)
        assert active
        np.testing.assert_array_equal(out, expected)
        phase = out[19:].sum(axis=0)
        assert phase.min() >= 0 and phase.max() <= t.S and phase.sum() == a.sum()
        t.advance(regs, 0, inverse=True)
        assert not regs[t.bank :].any()


def test_public_budgeted_evolution_and_equal_density():
    """Recover the known homogeneous-density flow from the public scheduled path."""
    cfg = Physics(ratio=1, sigma=0, gravity=0)
    shape = (2, 2, 4)
    z, _, x = np.indices(shape)
    values = initial(0.4 + 0.1 * z, 1e-5 + 2e-6 * np.cos(x), cfg)
    result = evolve(
        values,
        4,
        cfg,
        pressure_transport="balanced",
        phase_momentum="donor",
        storage="budgeted",
        banks=4,
        share_faces=True,
        compact_arithmetic=True,
    )
    expected = quantize(values, 48) / 2**48
    for _ in range(4):
        expected, _ = advance(expected, cfg)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="pressure transport"):
        build(shape, cfg, pressure_transport="invalid")


def test_frozen_capillary_operator_and_force_candidate():
    """Verify cubic pressure projection and the finite-time test for the candidate force."""
    from phase_flux_momentum.capillary_balance import spherical
    from phase_flux_momentum.balanced_pressure import droplet

    record = spherical(16)
    assert record["manufactured_constant_mu_error"] < 1e-12
    for case in ("existing_cell_force", "paired_face_candidate"):
        assert 0 < record[case]["relative_density_weighted_force_residual"] < 0.11
    assert (
        0.5 < droplet(16, 96, paired_capillary=True)["late_jump_over_laplace_mean"] < 2
    )


def test_droplet_pressure_masks_and_initialization_are_explicit():
    """Keep the droplet Laplace diagnostic valid and label its startup state."""
    from phase_flux_momentum.balanced_pressure import droplet

    base = droplet(16, 2)
    initialized = droplet(16, 2, pressure_initialization="laplace_step")
    assert base["inside_pressure_cells"] > 0
    assert base["outside_pressure_cells"] > 0
    assert base["pressure_initialization"] == "zero"
    assert initialized["pressure_initialization"] == "laplace_step"
    assert np.isfinite(initialized["late_jump_relative_mean_error"])
    with pytest.raises(ValueError, match="initialization"):
        droplet(16, 1, pressure_initialization="unknown")
    with pytest.raises(ValueError, match="grid n >= 16"):
        droplet(8, 1, pressure_initialization="zero")
