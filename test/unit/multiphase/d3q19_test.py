"""Small end-to-end invariants for the reversible D3Q19/D3Q7 solver."""

import numpy as np

from qlbm.multiphase import Physics, evolve
from qlbm.multiphase.initialization import dam_break_populations
from qlbm.multiphase.solver import quantize


def test_quantization_preserves_rounded_local_phase_sum():
    """Quantization preserves the rounded total phase ticks at each site."""
    populations = dam_break_populations((2, 2, 2))
    ticks = quantize(populations, 32)
    expected = np.rint(populations[19:].sum(axis=0) * (1 << 32)).astype(np.int64)
    np.testing.assert_array_equal(ticks[19:].sum(axis=0), expected)


def test_one_step_keeps_phase_volume_and_finite_populations():
    """The tiny gate-simulated step preserves phase volume and bounds."""
    initial = dam_break_populations((2, 2, 2))
    config = Physics.primary_validation()
    initial_phase_volume = float(initial[19:].sum())
    final = evolve(
        initial,
        steps=1,
        config=Physics(
            ratio=config.ratio,
            mu_ratio=config.mu_ratio,
            nu_liquid=config.nu_liquid,
            sigma=0.0,
            xi=config.xi,
            tau_phase=config.tau_phase,
            gravity=0.0,
        ),
        k=32,
        storage="history",
    )
    assert final.shape == initial.shape
    assert np.isfinite(final).all()
    assert abs(float(final[19:].sum()) - initial_phase_volume) <= 1e-10
    phase = final[19:].sum(axis=0)
    assert float(phase.min()) >= -1e-10
    assert float(phase.max()) <= 1.0 + 1e-10
