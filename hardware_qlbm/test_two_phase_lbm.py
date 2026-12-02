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
    def test_collision_and_periodic_stream_are_separate_conservative_stages(self):
        params = lbm.LBMParameters(
            rho_liquid=10.0,
            rho_gas=1.0,
            dynamic_viscosity_liquid=0.05,
            dynamic_viscosity_gas=0.07,
        )
        state = smooth_initial_state(params)
        collided = lbm.collide(state, params)
        self.assertEqual(collided.step, state.step)
        np.testing.assert_allclose(
            np.sum(collided.phase, axis=-1), np.sum(state.phase, axis=-1), atol=2e-14
        )
        np.testing.assert_allclose(
            np.sum(collided.flow, axis=-1), np.sum(state.flow, axis=-1), atol=2e-14
        )

        streamed = lbm.stream(collided)
        self.assertEqual(streamed.step, state.step + 1)
        advanced, _ = lbm.step(state, params)
        np.testing.assert_allclose(streamed.phase, advanced.phase, rtol=0.0, atol=2e-14)
        np.testing.assert_allclose(streamed.flow, advanced.flow, rtol=0.0, atol=2e-14)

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

    def test_discrete_capillary_pressure_initializer_balances_resolvable_force(self):
        y, x = np.indices((8, 8), dtype=np.float64)
        phi = 0.3 + 0.2 * np.cos(2.0 * np.pi * x / 8.0) + 0.1 * np.sin(
            2.0 * np.pi * (x + y) / 8.0
        )
        params = lbm.LBMParameters()
        pressure, diagnostics = lbm.capillary_pressure_balance(phi, params)
        state = lbm.initialize(
            phi,
            np.zeros(phi.shape + (2,), dtype=np.float64),
            pressure=pressure,
            params=params,
        )
        _, _, velocity, _, _ = lbm.macros(state, params)
        self.assertAlmostEqual(float(np.mean(pressure)), 0.0, places=14)
        self.assertGreater(diagnostics.max_capillary_force, 0.0)
        self.assertLess(diagnostics.max_unbalanced_force_divergence, 2e-14)
        np.testing.assert_allclose(velocity, 0.0, atol=2e-14)

    def test_capillary_pressure_initializer_supports_variable_density(self):
        y, x = np.indices((8, 8), dtype=np.float64)
        phi = 0.3 + 0.2 * np.cos(2.0 * np.pi * x / 8.0) + 0.1 * np.sin(
            2.0 * np.pi * (x + y) / 8.0
        )
        params = lbm.LBMParameters(rho_liquid=10.0, rho_gas=1.0)
        pressure, diagnostics = lbm.capillary_pressure_balance(phi, params)
        state = lbm.initialize(
            phi,
            np.zeros(phi.shape + (2,), dtype=np.float64),
            pressure=pressure,
            params=params,
        )
        density = params.density(phi)
        _, _, velocity, _, _ = lbm.macros(state, params)
        self.assertAlmostEqual(float(np.mean(density * pressure)), 0.0, places=14)
        self.assertTrue(np.isfinite(diagnostics.max_unbalanced_force))
        np.testing.assert_allclose(velocity, 0.0, atol=2e-14)

    def test_capillary_pressure_initializer_rejects_body_force(self):
        phi = np.zeros((4, 4), dtype=np.float64)
        with self.assertRaises(ValueError):
            lbm.capillary_pressure_balance(phi, lbm.LBMParameters(gravity=(0.0, -0.01)))

    def test_physical_pressure_removes_transformed_capillary_pressure(self):
        y, x = np.indices((8, 8), dtype=np.float64)
        phi = 0.2 + 0.3 * np.cos(2.0 * np.pi * x / 8.0) * np.sin(
            2.0 * np.pi * y / 8.0
        )
        transformed = np.full(phi.shape, 0.4)
        params = lbm.LBMParameters(rho_liquid=4.0, rho_gas=1.0)
        grad_phi = lbm.gradient(phi)
        expected = params.density(phi) * transformed - params.gradient_energy * np.sum(
            grad_phi * grad_phi, axis=-1
        )
        np.testing.assert_allclose(
            lbm.physical_pressure(phi, transformed, params), expected, atol=1e-14
        )

    def test_complete_kinetic_step_matches_independent_scalar_reference(self):
        density_pairs = ((1.0, 1.0), (10.0, 1.0), (100.0, 1.0), (1000.0, 1.2))
        for rho_liquid, rho_gas in density_pairs:
            with self.subTest(density_ratio=rho_liquid / rho_gas):
                params = lbm.LBMParameters(
                    rho_liquid=rho_liquid,
                    rho_gas=rho_gas,
                    dynamic_viscosity_liquid=0.05,
                    dynamic_viscosity_gas=0.07,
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
                self.assertAlmostEqual(
                    diagnostics.order_parameter_after, diagnostics.order_parameter_before, places=12
                )
                self.assertAlmostEqual(
                    diagnostics.mixture_mass_after, diagnostics.mixture_mass_before, places=10
                )
                np.testing.assert_allclose(
                    diagnostics.physical_momentum_before,
                    reference_diagnostics.physical_momentum_before,
                    rtol=2e-12,
                    atol=2e-14,
                )
                np.testing.assert_allclose(
                    diagnostics.physical_momentum_after,
                    reference_diagnostics.physical_momentum_after,
                    rtol=2e-12,
                    atol=2e-14,
                )
                np.testing.assert_allclose(
                    diagnostics.body_force_impulse,
                    reference_diagnostics.body_force_impulse,
                    rtol=0.0,
                    atol=2e-14,
                )
                np.testing.assert_allclose(
                    diagnostics.momentum_balance_residual,
                    reference_diagnostics.momentum_balance_residual,
                    rtol=2e-12,
                    atol=2e-14,
                )
                self.assertAlmostEqual(
                    reference_diagnostics.order_parameter_after,
                    reference_diagnostics.order_parameter_before,
                    places=12,
                )
                self.assertLessEqual(diagnostics.max_mach, params.max_mach)
                self.assertTrue(np.isfinite(actual.flow).all())
                self.assertTrue(np.isfinite(actual.phase).all())

    def test_uniform_gravity_momentum_budget_matches_external_impulse(self):
        params = lbm.LBMParameters(
            rho_liquid=5.0,
            rho_gas=1.0,
            gravity=(1e-4, -2e-4),
        )
        phi = np.full((4, 4), 0.25)
        velocity = np.zeros((4, 4, 2), dtype=np.float64)
        state = lbm.initialize(phi, velocity, params=params)

        advanced, diagnostics = lbm.step(state, params)
        reference_state, reference_diagnostics = reference.step(state, params)

        expected_impulse = 16.0 * float(params.density(phi[0, 0])) * np.asarray(
            params.gravity
        )
        np.testing.assert_allclose(
            np.asarray(diagnostics.physical_momentum_after)
            - np.asarray(diagnostics.physical_momentum_before),
            expected_impulse,
            rtol=2e-11,
            atol=2e-14,
        )
        np.testing.assert_allclose(
            diagnostics.body_force_impulse, expected_impulse, rtol=0.0, atol=2e-14
        )
        np.testing.assert_allclose(
            diagnostics.momentum_balance_residual, 0.0, rtol=0.0, atol=2e-14
        )
        np.testing.assert_allclose(advanced.flow, reference_state.flow, rtol=2e-12, atol=2e-14)
        np.testing.assert_allclose(
            diagnostics.momentum_balance_residual,
            reference_diagnostics.momentum_balance_residual,
            rtol=2e-12,
            atol=2e-14,
        )

    def test_ten_step_trajectory_matches_independent_scalar_reference(self):
        density_pairs = ((1.0, 1.0), (10.0, 1.0), (100.0, 1.0), (1000.0, 1.2))
        for rho_liquid, rho_gas in density_pairs:
            with self.subTest(density_ratio=rho_liquid / rho_gas):
                params = lbm.LBMParameters(
                    rho_liquid=rho_liquid,
                    rho_gas=rho_gas,
                    dynamic_viscosity_liquid=0.05 * rho_liquid,
                    dynamic_viscosity_gas=0.07 * rho_gas,
                    mobility=0.01,
                    phase_coupling=1.0,
                    bulk_energy=0.02,
                    gradient_energy=0.005,
                )
                vectorized = smooth_initial_state(params)
                scalar = vectorized
                for step_index in range(10):
                    vectorized, vectorized_diagnostics = lbm.step(vectorized, params)
                    scalar, scalar_diagnostics = reference.step(scalar, params)
                    self.assertEqual(vectorized.step, step_index + 1)
                    self.assertEqual(scalar.step, step_index + 1)
                    np.testing.assert_allclose(
                        vectorized.flow, scalar.flow, rtol=2e-12, atol=2e-14
                    )
                    np.testing.assert_allclose(
                        vectorized.phase, scalar.phase, rtol=2e-12, atol=2e-14
                    )
                    self.assertAlmostEqual(
                        vectorized_diagnostics.order_parameter_after,
                        scalar_diagnostics.order_parameter_after,
                        places=12,
                    )
                    self.assertAlmostEqual(
                        vectorized_diagnostics.mixture_mass_after,
                        scalar_diagnostics.mixture_mass_after,
                        places=10,
                    )
                    self.assertLessEqual(
                        vectorized_diagnostics.max_mach, params.max_mach
                    )

    def test_equilibria_and_sources_recover_required_d2q9_moments(self):
        params = lbm.LBMParameters()
        y, x = np.indices((4, 4), dtype=np.float64)
        phi = 0.1 + 0.03 * np.cos(2.0 * np.pi * x / 4.0)
        mu = 0.02 * np.sin(2.0 * np.pi * y / 4.0)
        velocity = np.empty((4, 4, 2), dtype=np.float64)
        velocity[..., 0] = 0.012
        velocity[..., 1] = -0.007
        pressure = 0.03 + 0.002 * np.sin(2.0 * np.pi * x / 4.0)

        phase_eq = lbm._phase_equilibrium(phi, velocity, mu, params)
        flow_eq = lbm._pressure_equilibrium(pressure, velocity)
        phase_mass = np.sum(phase_eq, axis=-1)
        phase_momentum = np.einsum("...i,id->...d", phase_eq, lbm.C)
        phase_second = np.einsum("...i,ia,ib->...ab", phase_eq, lbm.C, lbm.C)
        flow_mass = np.sum(flow_eq, axis=-1)
        flow_momentum = np.einsum("...i,id->...d", flow_eq, lbm.C)
        flow_second = np.einsum("...i,ia,ib->...ab", flow_eq, lbm.C, lbm.C)
        identity = np.eye(2)
        np.testing.assert_allclose(phase_mass, phi, atol=2e-14)
        np.testing.assert_allclose(phase_momentum, phi[..., None] * velocity, atol=2e-14)
        np.testing.assert_allclose(
            phase_second,
            phi[..., None, None] * velocity[..., :, None] * velocity[..., None, :]
            + params.phase_coupling * mu[..., None, None] * lbm.CS2 * identity,
            atol=3e-14,
        )
        np.testing.assert_allclose(flow_mass, pressure / lbm.CS2, atol=2e-14)
        np.testing.assert_allclose(flow_momentum, velocity, atol=2e-14)
        np.testing.assert_allclose(
            flow_second,
            pressure[..., None, None] * identity
            + velocity[..., :, None] * velocity[..., None, :],
            atol=3e-14,
        )

        acceleration = np.broadcast_to(np.array((0.002, -0.003)), velocity.shape)
        force = np.broadcast_to(np.array((0.004, 0.006)), velocity.shape)
        grad_pressure = np.broadcast_to(np.array((-0.001, 0.002)), velocity.shape)
        phase_source = lbm._phase_source(phi, acceleration)
        flow_source = lbm._flow_source(velocity, force, grad_pressure, 1.0)
        phase_source_moment = np.einsum("...i,id->...d", phase_source, lbm.C)
        flow_source_moment = np.einsum("...i,id->...d", flow_source, lbm.C)
        flow_source_second = np.einsum("...i,ia,ib->...ab", flow_source, lbm.C, lbm.C)
        force_minus_pressure = force - grad_pressure
        expected_second = (
            velocity[..., :, None] * force_minus_pressure[..., None, :]
            + force_minus_pressure[..., :, None] * velocity[..., None, :]
        )
        np.testing.assert_allclose(np.sum(phase_source, axis=-1), 0.0, atol=2e-14)
        np.testing.assert_allclose(phase_source_moment, phi[..., None] * acceleration, atol=2e-14)
        np.testing.assert_allclose(np.sum(flow_source, axis=-1), 0.0, atol=2e-14)
        np.testing.assert_allclose(flow_source_moment, force, atol=2e-14)
        np.testing.assert_allclose(flow_source_second, expected_second, atol=3e-14)

    def test_signed_populations_are_not_clipped(self):
        params = lbm.LBMParameters()
        state = smooth_initial_state(params)
        self.assertTrue(np.any(state.flow < 0.0) or np.any(state.phase < 0.0))

    def test_parameter_domains_are_checked(self):
        with self.assertRaises(ValueError):
            lbm.LBMParameters(dynamic_viscosity_liquid=0.0)
        with self.assertRaises(ValueError):
            lbm.LBMParameters(mobility=0.0)


if __name__ == "__main__":
    unittest.main()
