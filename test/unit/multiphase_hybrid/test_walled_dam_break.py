import unittest

import numpy as np

from examples.two_phase_dam_break import initial_tank
from qlbm.multiphase_hybrid import model
from qlbm.multiphase_hybrid.walled import mirror_populations


class TestWalledDamBreak(unittest.TestCase):
    def test_reflection_matches_independent_links_without_wraparound(self):
        ny, nx = 5, 6
        shape = (ny, nx, 9)
        pop = np.arange(np.prod(shape), dtype=float).reshape(shape)
        mirrored = mirror_populations(pop)
        streamed = model.stream(model.LBMState(mirrored, mirrored)).phase[:ny, :nx]
        oracle = np.zeros_like(pop)
        for sy, sx, i in np.ndindex(shape):
            dx, dy = (int(v) for v in model.C[i])
            ty, tx = sy + dy, sx + dx
            if tx < 0 or tx >= nx:
                tx, dx = sx, -dx
            if ty < 0 or ty >= ny:
                ty, dy = sy, -dy
            j = next(j for j, c in enumerate(model.C) if tuple(c) == (dx, dy))
            oracle[ty, tx, j] = pop[sy, sx, i]
        np.testing.assert_array_equal(streamed, oracle)

    def test_dam_break_starts_at_rest_and_conserves_phase(self):
        tank, state = initial_tank()
        phase0, u0 = tank.fields(state)
        self.assertLess(float(np.max(np.abs(u0))), 1e-11)
        for _ in range(5):
            state = tank.step(state)
        phase, velocity = tank.fields(state)
        self.assertEqual(state.step, 5)
        self.assertAlmostEqual(float(phase.sum()), float(phase0.sum()), places=10)
        self.assertGreater(float(np.max(np.abs(velocity))), 0.0)
        self.assertTrue(np.all(np.isfinite(phase)))


if __name__ == "__main__":
    unittest.main()
