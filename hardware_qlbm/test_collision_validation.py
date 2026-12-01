"""Focused tests for the D1Q3 reference and collision validation helpers."""
import unittest

import numpy as np

import collision_increment as collision
import collision_validation as validation
import collision_report_audit as artifact_audit


class TestCollisionValidation(unittest.TestCase):
    def test_equilibrium_conserves_mass_and_momentum_in_positive_domain(self):
        for velocity in validation.EQUILIBRIUM_VELOCITIES:
            state = validation.equilibrium(2.75, velocity)
            self.assertGreaterEqual(float(np.min(state)), 0.0)
            self.assertAlmostEqual(float(np.sum(state)), 2.75, places=14)
            self.assertAlmostEqual(float(state[2] - state[1]), 2.75 * velocity, places=14)

    def test_independent_scalar_reference_matches_varied_targets(self):
        for ratio in (1.0, 100.0, 1000.0 / 1.2):
            for omega in validation.OMEGA_PAIRS:
                for coupled in (False, True):
                    source = validation.make_nonequilibrium(ratio, seed=31)
                    target = collision.bgk1(source, omega, coupled)
                    reference = validation.scalar_reference(source, omega, coupled)
                    np.testing.assert_allclose(target, reference, rtol=2e-13, atol=2e-13)
                    self.assertGreaterEqual(float(np.min(target)), 0.0)

    def test_local_mass_and_required_momentum_invariants(self):
        source = validation.make_nonequilibrium(10.0, seed=17)
        for coupled in (False, True):
            target = collision.bgk1(source, (0.45, 0.85), coupled)
            source_mass, source_momentum = validation.local_moments(source)
            target_mass, target_momentum = validation.local_moments(target)
            np.testing.assert_allclose(target_mass, source_mass, rtol=1e-13, atol=1e-13)
            delta = target_momentum - source_momentum
            required = np.sum(delta, axis=1) if coupled else delta
            np.testing.assert_allclose(required, 0.0, atol=1e-13)

    def test_exact_local_channel_keeps_probability_and_decoded_phase_mass_distinct(self):
        source = validation.make_nonequilibrium(10.0, seed=3)
        target = collision.bgk1(source, (0.45, 0.85), coupled=True)
        decoded, resources = collision.simulate(
            collision.flat1(source),
            collision.flat1(target),
            5,
            (1, 2),
            collision.groups1(),
        )
        decoded = collision.unflat1(decoded)
        np.testing.assert_allclose(decoded, target, rtol=2e-11, atol=2e-12)
        self.assertAlmostEqual(resources["norm"], 1.0, places=13)
        np.testing.assert_allclose(decoded.sum(axis=1), source.sum(axis=1), rtol=2e-11, atol=2e-12)

    def test_positive_high_velocity_input_rejects_negative_equilibrium_target(self):
        source = np.zeros((4, 3, 2), dtype=np.float64)
        source[:, 0, :] = 0.1
        source[:, 2, :] = 0.9
        with self.assertRaisesRegex(ValueError, "negative BGK target"):
            collision.bgk1(source, (1.0, 1.0), coupled=False)

    def test_population_midpoint_witness_excludes_one_fixed_stochastic_map(self):
        witness = validation.population_map_linearity_witness()
        self.assertGreater(
            witness["max_abs_difference_F_of_midpoint_vs_midpoint_of_F"], 1e-3
        )
        self.assertTrue(all(value >= 0.0 for value in witness["equilibrium_plus_rest_left_right"]))
        self.assertTrue(all(value >= 0.0 for value in witness["equilibrium_minus_rest_left_right"]))

    def test_pure_amplitude_witness_has_nonzero_quadratic_channel_obstruction(self):
        witness = validation.pure_amplitude_fixed_channel_witness()
        self.assertAlmostEqual(
            witness["quadratic_coefficients_constant_linear_quadratic"][2], -0.5
        )
        self.assertLessEqual(witness["max_abs_error_vs_derived_polynomial"], 2e-14)
        self.assertEqual(len(witness["sample_t"]), 5)

    def test_saved_416_case_report_recomputes_independently(self):
        summary = artifact_audit.audit()
        self.assertEqual(summary["case_count"], 416)
        self.assertEqual(summary["statevector_case_count"], 64)
        self.assertTrue(summary["artifact_metrics_match_report"])


if __name__ == "__main__":
    unittest.main()
