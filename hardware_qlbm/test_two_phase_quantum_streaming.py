"""Logical tests for 10-qubit signed two-distribution D2Q9 streaming."""
import unittest

import numpy as np

import two_phase_lbm as lbm
import two_phase_quantum_streaming as transport
import two_phase_lbm_reference as lbm_reference


def signed_state(params: lbm.LBMParameters = lbm.LBMParameters()) -> lbm.LBMState:
    y, x = np.indices((4, 4), dtype=np.float64)
    angle_x = 2.0 * np.pi * x / 4.0
    angle_y = 2.0 * np.pi * y / 4.0
    phi = 0.2 + 0.02 * np.cos(angle_x) * np.sin(angle_y)
    velocity = np.empty((4, 4, 2), dtype=np.float64)
    velocity[..., 0] = 0.005 * np.sin(angle_x) * np.cos(angle_y)
    velocity[..., 1] = -0.005 * np.cos(angle_x) * np.sin(angle_y)
    return lbm.initialize(phi, velocity, pressure=0.0, params=params)


class TestTwoPhaseQuantumStreaming(unittest.TestCase):
    def test_all_10_qubit_basis_labels_follow_reversible_periodic_map(self):
        report = transport.verify_streaming_permutation()
        self.assertEqual(report["qubits"], 10)
        self.assertEqual(report["basis_states_checked"], 1024)
        self.assertEqual(report["valid_population_label_states"], 576)
        self.assertEqual(report["padded_direction_label_states"], 448)
        self.assertEqual(report["valid_population_basis_labels_checked"], 576)
        self.assertTrue(report["all_basis_destinations_unique"])
        self.assertTrue(report["inverse_checked_on_all_basis_states"])
        self.assertTrue(report["four_step_periodic_return_checked_on_all_basis_states"])
        self.assertEqual(report["logical_controlled_x_count"], 8)
        self.assertEqual(report["max_logical_controls"], 3)
        self.assertEqual(report["direct_direction_code_baseline"]["controlled_x_count"], 24)
        self.assertEqual(report["direct_direction_code_baseline"]["max_controls"], 5)
        self.assertAlmostEqual(report["logical_controlled_x_reduction_fraction_vs_direct_code"], 2.0 / 3.0)
        self.assertEqual(report["baseline_complex_superposition_max_amplitude_error"], 0.0)
        self.assertFalse(report["qiskit_transpilation_or_hardware_target_used"])

    def test_signed_populations_stream_and_decode_against_coordinate_reference(self):
        state = signed_state()
        self.assertLess(float(np.min(state.flow)), 0.0)
        self.assertGreater(float(np.max(state.flow)), 0.0)
        self.assertLess(float(np.min(state.phase)), 0.0)
        self.assertGreater(float(np.max(state.phase)), 0.0)

        amplitudes, normalization = transport.encode_signed_populations(
            state.flow, state.phase
        )
        decoded_flow, decoded_phase = transport.decode_signed_probabilities(
            np.abs(amplitudes) ** 2, normalization
        )
        np.testing.assert_allclose(decoded_flow, state.flow, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(decoded_phase, state.phase, rtol=2e-14, atol=2e-14)

        report = transport.validate_population_streaming(
            state.flow, state.phase, shots=8192, seed=17
        )
        self.assertLess(report["exact_decoded_vs_classical_max_abs_error"], 2e-14)
        self.assertEqual(report["sampled_count_total"], 8192)
        expected_support = int(np.count_nonzero(state.flow) + np.count_nonzero(state.phase))
        self.assertEqual(report["nonzero_population_values"], expected_support)
        self.assertEqual(report["nonzero_signed_label_support"], expected_support)
        self.assertGreater(report["sampled_population_errors"]["flow_max_abs"], 0.0)
        self.assertGreater(report["sampled_population_errors"]["phase_max_abs"], 0.0)

    def test_exact_logical_hybrid_step_matches_classical_lbm_and_reference(self):
        params = lbm.LBMParameters(
            rho_liquid=10.0,
            rho_gas=1.0,
            dynamic_viscosity_liquid=0.05,
            dynamic_viscosity_gas=0.07,
            mobility=0.01,
            phase_coupling=1.0,
            bulk_energy=0.02,
            gradient_energy=0.005,
        )
        state = signed_state(params)
        target, target_diagnostics = lbm.step(state, params)
        expected, _ = lbm_reference.step(state, params)
        hybrid, hybrid_diagnostics = transport.logical_hybrid_step_exact(state, params)
        self.assertEqual(hybrid.step, state.step + 1)
        np.testing.assert_allclose(hybrid.flow, target.flow, rtol=2e-13, atol=2e-14)
        np.testing.assert_allclose(hybrid.phase, target.phase, rtol=2e-13, atol=2e-14)
        np.testing.assert_allclose(hybrid.flow, expected.flow, rtol=2e-12, atol=2e-13)
        np.testing.assert_allclose(hybrid.phase, expected.phase, rtol=2e-12, atol=2e-13)
        self.assertAlmostEqual(
            hybrid_diagnostics.mixture_mass_after,
            target_diagnostics.mixture_mass_after,
            places=10,
        )

    def test_exact_logical_hybrid_applies_conservative_phase_bounds_policy(self):
        params = lbm.LBMParameters(phase_bounds_policy="mass_conservative_l2")
        phi = np.full((4, 4), 0.99, dtype=np.float64)
        velocity = np.zeros((4, 4, 2), dtype=np.float64)
        state = lbm.initialize(phi, velocity, params=params)
        phase = state.phase.copy()
        phase[1, 1, 3] += 2.0
        phase[1, 1, 0] -= 2.0
        state = lbm.LBMState(state.flow, phase)

        expected, expected_diagnostics = lbm_reference.step(state, params)
        hybrid, hybrid_diagnostics = transport.logical_hybrid_step_exact(
            state, params
        )

        self.assertTrue(expected_diagnostics.phase_bounds_projection_applied)
        self.assertTrue(hybrid_diagnostics.phase_bounds_projection_applied)
        np.testing.assert_allclose(hybrid.flow, expected.flow, rtol=2e-12, atol=2e-14)
        np.testing.assert_allclose(hybrid.phase, expected.phase, rtol=2e-12, atol=2e-14)
        self.assertGreaterEqual(hybrid_diagnostics.min_phi, -1.0)
        self.assertLessEqual(hybrid_diagnostics.max_phi, 1.0)

    def test_ten_step_exact_logical_hybrid_trajectory_matches_scalar_reference(self):
        params = lbm.LBMParameters(
            rho_liquid=10.0,
            rho_gas=1.0,
            dynamic_viscosity_liquid=0.05,
            dynamic_viscosity_gas=0.07,
            mobility=0.01,
            phase_coupling=1.0,
            bulk_energy=0.02,
            gradient_energy=0.005,
        )
        hybrid = signed_state(params)
        reference = signed_state(params)
        for _ in range(10):
            hybrid, hybrid_diagnostics = transport.logical_hybrid_step_exact(
                hybrid, params
            )
            reference, reference_diagnostics = lbm_reference.step(reference, params)
            np.testing.assert_allclose(
                hybrid.flow, reference.flow, rtol=2e-12, atol=2e-13
            )
            np.testing.assert_allclose(
                hybrid.phase, reference.phase, rtol=2e-12, atol=2e-13
            )
            self.assertAlmostEqual(
                hybrid_diagnostics.mixture_mass_after,
                reference_diagnostics.mixture_mass_after,
                places=10,
            )
            np.testing.assert_allclose(
                hybrid_diagnostics.momentum_balance_residual,
                reference_diagnostics.momentum_balance_residual,
                rtol=2e-10,
                atol=2e-13,
            )

    def test_invalid_shapes_and_zero_normalization_are_rejected(self):
        with self.assertRaises(ValueError):
            transport.encode_signed_populations(np.zeros((4, 4, 8)), np.zeros((4, 4, 8)))
        with self.assertRaises(ValueError):
            transport.encode_signed_populations(np.zeros((4, 4, 9)), np.zeros((4, 4, 9)))


if __name__ == "__main__":
    unittest.main()
