"""Regression for normalization in the 64x64 periodic example."""
import math
import unittest

import numpy as np

from examples.two_phase_periodic import initial_phase, parameters
from qlbm.multiphase_hybrid import initialize, run_solver
from qlbm.multiphase_hybrid.streaming import encode_signed_populations


class TestHybridNormalization(unittest.TestCase):
    def test_periodic_ellipse_matches_classical_at_first_failing_step(self):
        params = parameters()
        phi = initial_phase(64, params, amplitude=0.99)
        initial = initialize(phi, np.zeros(phi.shape + (2,)), params=params)
        logical = run_solver(initial, params, steps=3, mode="logical_exact").state
        classical = run_solver(initial, params, steps=3, mode="classical").state
        self.assertEqual(logical.step, 3)
        np.testing.assert_allclose(logical.flow, classical.flow, rtol=0, atol=1e-12)
        np.testing.assert_allclose(logical.phase, classical.phase, rtol=0, atol=1e-12)
        amplitudes, _ = encode_signed_populations(logical.flow, logical.phase)
        self.assertLessEqual(abs(math.fsum(np.square(amplitudes.real)) - 1.0), 2e-15)
