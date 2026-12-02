"""Tests for the periodic two-distribution D2Q9 phase-field LBM step."""
import unittest

import numpy as np

import two_phase_lbm as lbm
import two_phase_lbm_reference as reference


def smooth_initial_state(params: lbm.LBMParameters) -> lbm.LBMState:
    y, x = np.indices((4, 4), dtype=np.float64)
    angle_x = 2.0 * np.pi * x / 4.0
    angle_y = 2.0 * np.pi * y / 4.0
    phi = 0.2 + 0.02 * np.cos(angle_x) * np.sin(angle_y)
    velocity = np.empty((4, 4, 2), dtype=np.float64)
    velocity[..., 0] = 0.005 * np.sin(angle_x) * np.cos(angle_y)
    velocity[..., 1] = -0.005 * np.cos(angle_x) * np.sin(angle_y)
    return lbm.initialize(phi, velocity, params=params)


class TestTwoPhaseLBM(unittest.TestCase):
    def test_uniform_equilibrium_is_stationary(self):
        params = lbm.LBMParameters()
        phi = np.full((4, 4), 0.25)
        velocity = np.zeros((4, 4, 2))
        state = lbm.initialize(phi, velocity, params=params)
        advanced, diagnostics = lbm.step(state, params)
        phi_after, _, velocity_after, _, _ = lbm.macros(advanced, params)
        np.testing.assert_allclose(phi_after, phi, atol=1e-14)
        np.testing.assert_allclose(velocity_after, velocity, atol=1e-14)
        self.assertAlmostEqual(diagnostics.order_parameter_after, diagnostics.order_parameter_before, places=12)

    def test_complete_kinetic_step_matches_independent_scalar_reference(self):
        params = lbm.LBMParameters(
            density=1.0,
            kinematic_viscosity=0.05,
            mobility=0.01,
            phase_coupling=1.0,
            bulk_energy=0.02,
            gradient_energy=0.005,
        )
        state = smooth_initial_state(params)
        actual, diagnostics = lbm.step(state, params)
        expected, reference_diagnostics = reference.step(state, params)
        np.testing.assert_allclose(actual.phase, expected.phase, rtol=2e-12, atol=2e-13)
        np.testing.assert_allclose(actual.flow, expected.flow, rtol=2e-12, atol=2e-13)
        self.assertAlmostEqual(diagnostics.order_parameter_after, diagnostics.order_parameter_before, places=12)
        self.assertAlmostEqual(
            reference_diagnostics.order_parameter_after,
            reference_diagnostics.order_parameter_before,
            places=12,
        )
        self.assertLessEqual(diagnostics.max_mach, params.max_mach)
        self.assertTrue(np.isfinite(actual.flow).all())
        self.assertTrue(np.isfinite(actual.phase).all())

    def test_signed_populations_are_not_clipped(self):
        params = lbm.LBMParameters()
        state = smooth_initial_state(params)
        self.assertTrue(np.any(state.flow < 0.0) or np.any(state.phase < 0.0))

    def test_parameter_domains_are_checked(self):
        with self.assertRaises(ValueError):
            lbm.LBMParameters(kinematic_viscosity=0.0)
        with self.assertRaises(ValueError):
            lbm.LBMParameters(mobility=0.0)


if __name__ == "__main__":
    unittest.main()
