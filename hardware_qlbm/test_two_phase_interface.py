"""Physical interface checks for the periodic continuum NSCH backend."""
import unittest

import numpy as np

import two_phase_interface_validation as interface


class TestTwoPhaseInterfaces(unittest.TestCase):
    def test_planar_interface_stays_stationary_and_conserves_phase_mass(self):
        metrics, arrays = interface._planar_interface()
        self.assertEqual(metrics["initial_crossings"], [16.0, 48.0])
        self.assertEqual(metrics["final_crossings"], [16.0, 48.0])
        self.assertLessEqual(metrics["maximum_speed"], 1e-12)
        self.assertLessEqual(abs(metrics["phase_mass_error"]), 1e-10)
        np.testing.assert_array_equal(
            arrays["planar_velocity_after"],
            np.zeros_like(arrays["planar_velocity_after"]),
        )

    def test_static_drop_pressure_matches_independent_diffuse_stress_integral(self):
        metrics, arrays = interface._static_drop(1.0)
        self.assertLess(metrics["relative_error_to_diffuse_reference"], 5e-5)
        self.assertLess(metrics["maximum_speed"], 1e-8)
        self.assertLess(metrics["maximum_divergence"], 1e-10)
        self.assertLess(abs(metrics["phase_mass_error"]), 1e-9)
        self.assertGreater(np.ptp(arrays["drop_pressure_after_dx_1p0"]), 0.0)


if __name__ == "__main__":
    unittest.main()
