import unittest

import numpy as np

from examples.two_phase_dam_break import initial_tank
from qlbm.multiphase_hybrid import model
from qlbm.multiphase_hybrid.walled import mirror_populations
from qlbm.multiphase_hybrid.wall_streaming import (
    logical_stream, logical_wall_step, simulate_gate_list, tiny_wall_gates, wall_operator,
)


class TestLogicalWallStreaming(unittest.TestCase):
    def test_gate_list_matches_every_basis_state(self):
        bits, gates = tiny_wall_gates()
        dest, _ = wall_operator(4, 4)
        np.testing.assert_array_equal(simulate_gate_list(bits, gates), dest)

    def test_padded_dam_break_permutation_with_signed_data(self):
        shape = (24, 48, 9)
        rng = np.random.default_rng(42)
        flow, phase = rng.normal(size=shape), rng.normal(size=shape)
        out = logical_stream(model.LBMState(flow, phase))
        expected = model.stream(model.LBMState(mirror_populations(flow), mirror_populations(phase)))
        np.testing.assert_allclose(out.flow, expected.flow[:24, :48], atol=2e-15, rtol=2e-15)
        np.testing.assert_allclose(out.phase, expected.phase[:24, :48], atol=2e-15, rtol=2e-15)

    def test_coupled_wall_dam_break_step(self):
        tank, initial = initial_tank(0.00055, 0.68)
        classical, logical = initial, initial
        for _ in range(3):
            classical = tank.step(classical)
            logical = logical_wall_step(tank, logical)
        for name in ('flow', 'phase'):
            np.testing.assert_allclose(getattr(logical, name), getattr(classical, name), atol=1e-13)
