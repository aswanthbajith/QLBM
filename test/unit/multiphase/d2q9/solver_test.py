"""Tests for the periodic two-distribution D2Q9 phase-field LBM step."""

# Test method names carry the test intent without duplicate docstrings.
# ruff: noqa: D101, D102

import unittest
from dataclasses import replace
from typing import cast

import numpy as np

from qlbm.multiphase.d2q9 import reference
from qlbm.multiphase.d2q9 import solver as lbm


def smooth_initial_state(params: lbm.LBMParameters) -> lbm.LBMState:
    """Build a smooth, periodic state for the small solver tests."""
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
        self.assertAlmostEqual(
            diagnostics.order_parameter_after,
            diagnostics.order_parameter_before,
            places=12,
        )

    def test_discrete_capillary_pressure_initializer_balances_resolvable_force(self):
        y, x = np.indices((8, 8), dtype=np.float64)
        phi = (
            0.3
            + 0.2 * np.cos(2.0 * np.pi * x / 8.0)
            + 0.1 * np.sin(2.0 * np.pi * (x + y) / 8.0)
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
        phi = (
            0.3
            + 0.2 * np.cos(2.0 * np.pi * x / 8.0)
            + 0.1 * np.sin(2.0 * np.pi * (x + y) / 8.0)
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
        phi = 0.2 + 0.3 * np.cos(2.0 * np.pi * x / 8.0) * np.sin(2.0 * np.pi * y / 8.0)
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
                np.testing.assert_allclose(
                    actual.phase, expected.phase, rtol=2e-12, atol=2e-13
                )
                np.testing.assert_allclose(
                    actual.flow, expected.flow, rtol=2e-12, atol=2e-13
                )
                self.assertAlmostEqual(
                    diagnostics.order_parameter_after,
                    diagnostics.order_parameter_before,
                    places=12,
                )
                self.assertAlmostEqual(
                    diagnostics.mixture_mass_after,
                    diagnostics.mixture_mass_before,
                    places=10,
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

    def test_scalar_reference_large_grid_requires_explicit_cell_limit(self):
        params = lbm.LBMParameters()
        phi = np.full((8, 8), 0.1, dtype=np.float64)
        state = lbm.initialize(phi, np.zeros((8, 8, 2)), params=params)
        with self.assertRaises(ValueError):
            reference.step(state, params)
        with self.assertRaises(ValueError):
            reference.step(state, params, max_cells=15)

        vectorized, _ = lbm.step(state, params)
        scalar, _ = reference.step(state, params, max_cells=64)
        np.testing.assert_allclose(vectorized.flow, scalar.flow, rtol=2e-12, atol=2e-14)
        np.testing.assert_allclose(
            vectorized.phase, scalar.phase, rtol=2e-12, atol=2e-14
        )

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

        expected_impulse = (
            16.0 * float(params.density(phi[0, 0])) * np.asarray(params.gravity)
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
        np.testing.assert_allclose(
            advanced.flow, reference_state.flow, rtol=2e-12, atol=2e-14
        )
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
        np.testing.assert_allclose(
            phase_momentum, phi[..., None] * velocity, atol=2e-14
        )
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
        np.testing.assert_allclose(
            phase_source_moment, phi[..., None] * acceleration, atol=2e-14
        )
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
        with self.assertRaises(ValueError):
            lbm.LBMParameters(phase_bounds_policy="cellwise_clip")

    def test_mass_conservative_phase_projection_matches_scalar_kkt_reference(self):
        raw = np.asarray(
            [
                [1.12, 0.94, 0.75, 0.60],
                [-1.08, -0.91, -0.62, -0.30],
                [0.20, 0.10, -0.05, 0.00],
                [-0.12, 0.06, 0.18, 0.22],
            ],
            dtype=np.float64,
        )
        target_mass = float(np.sum(raw))
        projected, diagnostics = lbm.project_phase_field_mass_conservatively(
            raw, target_mass
        )
        scalar, scalar_diagnostics = reference._project_phase_mass_scalar(
            raw, target_mass
        )

        self.assertTrue(diagnostics.applied)
        np.testing.assert_allclose(projected, scalar, rtol=0.0, atol=2e-14)
        self.assertGreaterEqual(float(np.min(projected)), -1.0)
        self.assertLessEqual(float(np.max(projected)), 1.0)
        self.assertAlmostEqual(float(np.sum(projected)), target_mass, places=12)
        self.assertAlmostEqual(
            diagnostics.mass_residual, scalar_diagnostics.mass_residual, places=14
        )

        free = np.abs(projected) < 1.0 - 1e-10
        lagrange_shift = raw[free] - projected[free]
        self.assertGreater(int(np.count_nonzero(free)), 1)
        np.testing.assert_allclose(
            lagrange_shift,
            np.full(lagrange_shift.shape, lagrange_shift[0]),
            rtol=0.0,
            atol=2e-14,
        )

    def test_mass_conservative_projection_is_identity_when_phase_is_bounded(self):
        raw = np.linspace(-0.9, 0.9, 16, dtype=np.float64).reshape(4, 4)
        projected, diagnostics = lbm.project_phase_field_mass_conservatively(
            raw, float(np.sum(raw))
        )
        np.testing.assert_array_equal(projected, raw)
        self.assertFalse(diagnostics.applied)
        with self.assertRaises(ValueError):
            lbm.project_phase_field_mass_conservatively(raw, 17.0)
        with self.assertRaises(ValueError):
            reference._project_phase_mass_scalar(raw, 17.0)
        with self.assertRaises(ValueError):
            lbm.project_phase_field_mass_conservatively(raw, 0.0, iterations=0)
        with self.assertRaises(ValueError):
            lbm.project_phase_field_mass_conservatively(
                raw, 0.0, iterations=cast(int, 1.5)
            )

    def test_mass_conservative_projection_enforces_target_for_bounded_input(self):
        raw = np.full((4, 4), 0.2, dtype=np.float64)
        target_mass = 2.0
        projected, diagnostics = lbm.project_phase_field_mass_conservatively(
            raw, target_mass
        )
        scalar, scalar_diagnostics = reference._project_phase_mass_scalar(
            raw, target_mass
        )

        self.assertTrue(diagnostics.applied)
        self.assertTrue(scalar_diagnostics.applied)
        np.testing.assert_allclose(projected, 0.125, rtol=0.0, atol=2e-14)
        np.testing.assert_allclose(projected, scalar, rtol=0.0, atol=2e-14)
        self.assertAlmostEqual(float(np.sum(projected)), target_mass, places=13)

    def test_periodic_face_flux_reconstructs_zero_mean_phase_increment(self):
        rng = np.random.default_rng(411)
        increment = rng.normal(size=(8, 8))
        increment -= np.mean(increment)

        actual_increment, flux_x, flux_y, residual = (
            lbm._periodic_flux_for_phase_increment(increment)
        )
        reconstructed = -(
            flux_x - np.roll(flux_x, 1, axis=1) + flux_y - np.roll(flux_y, 1, axis=0)
        )

        np.testing.assert_allclose(actual_increment, increment, atol=2e-15, rtol=0.0)
        np.testing.assert_allclose(
            reconstructed, actual_increment, atol=2e-14, rtol=0.0
        )
        self.assertLess(residual, 2e-14)
        self.assertAlmostEqual(float(np.sum(actual_increment)), 0.0, places=13)

    def test_mass_conservative_flux_bounds_repair_matches_scalar_reference(self):
        params = lbm.LBMParameters(
            rho_liquid=10.0,
            rho_gas=1.0,
            dynamic_viscosity_liquid=0.05,
            dynamic_viscosity_gas=0.07,
            phase_bounds_policy="mass_conservative_flux",
        )
        phi = np.full((4, 4), 0.99)
        velocity = np.zeros((4, 4, 2), dtype=np.float64)
        velocity[..., 0] = 0.005
        initial = lbm.initialize(phi, velocity, params=params)
        phase = initial.phase.copy()
        phase[1, 1, 3] += 2.0
        phase[1, 1, 0] -= 2.0
        initial = lbm.LBMState(initial.flow, phase)

        with self.assertRaises(ValueError):
            lbm.step(initial, replace(params, phase_bounds_policy="reject"))

        streamed = lbm.stream(lbm.collide(initial, params))
        streamed_phase_momentum = np.einsum("...i,id->...d", streamed.phase, lbm.C)
        actual, diagnostics = lbm.step(initial, params)
        expected, reference_diagnostics = reference.step(initial, params)
        actual_phi = np.sum(actual.phase, axis=-1)
        actual_phase_momentum = np.einsum("...i,id->...d", actual.phase, lbm.C)

        self.assertEqual(actual.step, initial.step + 1)
        self.assertGreaterEqual(float(np.min(actual_phi)), -1.0)
        self.assertLessEqual(float(np.max(actual_phi)), 1.0)
        self.assertAlmostEqual(float(np.sum(actual_phi)), float(np.sum(phi)), places=12)
        self.assertTrue(diagnostics.phase_bounds_projection_applied)
        self.assertTrue(diagnostics.phase_bounds_projection_flux_reconstruction_applied)
        self.assertTrue(
            diagnostics.phase_bounds_projection_momentum_flux_correction_applied
        )
        self.assertGreater(diagnostics.phase_bounds_projection_max_abs_face_flux, 0.0)
        self.assertLess(
            diagnostics.phase_bounds_projection_flux_reconstruction_residual,
            2e-12,
        )
        self.assertAlmostEqual(
            diagnostics.phase_bounds_projection_mass_residual, 0.0, places=12
        )
        np.testing.assert_allclose(
            actual_phase_momentum, streamed_phase_momentum, rtol=0.0, atol=2e-14
        )
        np.testing.assert_allclose(actual.flow, expected.flow, rtol=2e-12, atol=2e-14)
        np.testing.assert_allclose(actual.phase, expected.phase, rtol=2e-12, atol=2e-14)
        np.testing.assert_allclose(
            diagnostics.momentum_balance_residual,
            reference_diagnostics.momentum_balance_residual,
            rtol=2e-10,
            atol=2e-13,
        )

    def test_flux_bounds_repair_does_not_decode_negative_raw_mixture_density(self):
        params = lbm.LBMParameters(
            rho_liquid=1.0,
            rho_gas=0.0012,
            dynamic_viscosity_liquid=0.001,
            dynamic_viscosity_gas=1.2e-6,
            mobility=1e-8,
            phase_coupling=1.0,
            bulk_energy=1e-10,
            gradient_energy=1e-10,
            phase_bounds_policy="mass_conservative_flux",
        )
        initial = lbm.initialize(
            np.full((4, 4), 0.9), np.zeros((4, 4, 2)), params=params
        )
        raw_phi = np.full((4, 4), 0.9)
        raw_phi[1, 1] = -1.0033
        self.assertLess(float(np.min(params.density(raw_phi))), 0.0)
        streamed = lbm.LBMState(
            flow=initial.flow,
            phase=lbm.W[None, None, :] * raw_phi[..., None],
            step=initial.step,
        )

        actual, diagnostics = lbm.apply_phase_bounds_flux_correction(streamed, params)
        expected, reference_diagnostics = (
            reference._apply_phase_bounds_flux_correction_scalar(streamed, params)
        )
        actual_phi = np.sum(actual.phase, axis=-1)

        self.assertGreaterEqual(float(np.min(actual_phi)), -1.0)
        self.assertLessEqual(float(np.max(actual_phi)), 1.0)
        self.assertAlmostEqual(
            float(np.sum(actual_phi)), float(np.sum(raw_phi)), places=12
        )
        self.assertTrue(diagnostics.flux_reconstruction_applied)
        np.testing.assert_allclose(actual.phase, expected.phase, rtol=2e-11, atol=2e-13)
        np.testing.assert_allclose(actual.flow, expected.flow, rtol=2e-11, atol=2e-13)
        self.assertTrue(reference_diagnostics.flux_reconstruction_applied)

    def test_d2q9_phase_free_energy_has_the_declared_chemical_potential(self):
        y, x = np.indices((8, 8), dtype=np.float64)
        phi = 0.1 + 0.1 * np.cos(2.0 * np.pi * x / 8.0) * np.sin(2.0 * np.pi * y / 8.0)
        direction = np.sin(2.0 * np.pi * x / 8.0) + 0.3 * np.cos(2.0 * np.pi * y / 8.0)
        params = lbm.LBMParameters(bulk_energy=0.03, gradient_energy=0.007)
        epsilon = 1e-6
        finite_difference = (
            lbm.phase_free_energy(phi + epsilon * direction, params)
            - lbm.phase_free_energy(phi - epsilon * direction, params)
        ) / (2.0 * epsilon)
        variational_derivative = float(
            np.sum(lbm.chemical_potential(phi, params) * direction)
        )
        self.assertAlmostEqual(finite_difference, variational_derivative, places=9)
        self.assertAlmostEqual(
            lbm.phase_free_energy(phi, params),
            reference._phase_free_energy_scalar(phi, params),
            places=14,
        )

    def test_mass_conservative_step_recovers_overshoot_and_matches_reference(self):
        params = lbm.LBMParameters(phase_bounds_policy="mass_conservative_l2")
        phi = np.full((4, 4), 0.99, dtype=np.float64)
        velocity = np.zeros((4, 4, 2), dtype=np.float64)
        state = lbm.initialize(phi, velocity, params=params)
        phase = state.phase.copy()
        phase[1, 1, 3] += 2.0
        phase[1, 1, 0] -= 2.0
        state = lbm.LBMState(state.flow, phase)

        with self.assertRaises(ValueError):
            lbm.step(state, replace(params, phase_bounds_policy="reject"))

        collided = lbm.stream(lbm.collide(state, params))
        raw_phi = np.sum(collided.phase, axis=-1)
        raw_energy = lbm.phase_free_energy(raw_phi, params)
        raw_phase_momentum = np.einsum("...i,id->...d", collided.phase, lbm.C)
        actual, diagnostics = lbm.step(state, params)
        expected, reference_diagnostics = reference.step(state, params)
        actual_phi = np.sum(actual.phase, axis=-1)
        actual_phase_momentum = np.einsum("...i,id->...d", actual.phase, lbm.C)

        self.assertTrue(diagnostics.phase_bounds_projection_applied)
        self.assertTrue(reference_diagnostics.phase_bounds_projection_applied)
        self.assertGreaterEqual(float(np.min(actual_phi)), -1.0)
        self.assertLessEqual(float(np.max(actual_phi)), 1.0)
        self.assertAlmostEqual(
            diagnostics.order_parameter_after,
            diagnostics.order_parameter_before,
            places=12,
        )
        self.assertAlmostEqual(
            diagnostics.phase_bounds_projection_mass_residual, 0.0, places=12
        )
        self.assertAlmostEqual(
            diagnostics.phase_bounds_projection_free_energy_change,
            lbm.phase_free_energy(actual_phi, params) - raw_energy,
            places=14,
        )
        self.assertAlmostEqual(
            diagnostics.phase_bounds_projection_free_energy_change,
            reference_diagnostics.phase_bounds_projection_free_energy_change,
            places=14,
        )
        np.testing.assert_allclose(actual.flow, expected.flow, rtol=2e-12, atol=2e-14)
        np.testing.assert_allclose(actual.phase, expected.phase, rtol=2e-12, atol=2e-14)
        np.testing.assert_allclose(
            actual_phase_momentum, raw_phase_momentum, rtol=0.0, atol=2e-14
        )

    def test_profile_flux_corrected_step_matches_independent_scalar_reference(self):
        ny = nx = 8
        y, x = np.indices((ny, nx), dtype=np.float64)
        phi = 0.18 + 0.12 * np.cos(2.0 * np.pi * x / nx) * np.sin(2.0 * np.pi * y / ny)
        velocity = np.zeros(phi.shape + (2,), dtype=np.float64)
        velocity[..., 0] = 0.002 * np.sin(2.0 * np.pi * y / ny)
        params = lbm.LBMParameters(
            rho_liquid=10.0,
            rho_gas=1.0,
            dynamic_viscosity_liquid=0.05,
            dynamic_viscosity_gas=0.05,
            mobility=1e-4,
            phase_coupling=0.1,
            bulk_energy=0.03,
            gradient_energy=0.007,
            profile_correction_width=4.0,
        )
        state = lbm.initialize(phi, velocity, params=params)

        actual, diagnostics = lbm.step(state, params)
        expected, reference_diagnostics = reference.step(
            state, params, max_cells=ny * nx
        )

        self.assertTrue(diagnostics.profile_flux_correction_applied)
        self.assertTrue(reference_diagnostics.profile_flux_correction_applied)
        self.assertAlmostEqual(
            cast(float, diagnostics.profile_flux_correction_width), 4.0
        )
        self.assertAlmostEqual(
            diagnostics.profile_flux_correction_mass_residual, 0.0, places=12
        )
        self.assertAlmostEqual(
            diagnostics.order_parameter_after,
            diagnostics.order_parameter_before,
            places=12,
        )
        np.testing.assert_allclose(actual.phase, expected.phase, rtol=3e-12, atol=3e-13)
        np.testing.assert_allclose(actual.flow, expected.flow, rtol=3e-12, atol=3e-13)

    def test_profile_flux_correction_preserves_local_phase_first_moment(self):
        ny = nx = 8
        y, x = np.indices((ny, nx), dtype=np.float64)
        phi = 0.2 + 0.1 * np.cos(2.0 * np.pi * x / nx)
        params = lbm.LBMParameters(
            rho_liquid=10.0,
            rho_gas=1.0,
            dynamic_viscosity_liquid=0.5,
            dynamic_viscosity_gas=0.05,
            profile_correction_width=4.0,
        )
        velocity = np.zeros(phi.shape + (2,))
        velocity[..., 0] = 0.01
        velocity[..., 1] = -0.005
        state = lbm.initialize(phi, velocity, params=params)
        raw = lbm.stream(lbm.collide(state, params))
        raw_phi, _, raw_velocity, _, _ = lbm.macros(raw, params)
        raw_physical_momentum = np.sum(
            params.density(raw_phi)[..., None] * raw_velocity, axis=(0, 1)
        )

        corrected, correction = lbm.apply_profile_flux_correction(raw, params)
        raw_momentum = np.einsum("...i,id->...d", raw.phase, lbm.C)
        corrected_momentum = np.einsum("...i,id->...d", corrected.phase, lbm.C)
        corrected_phi, _, corrected_velocity, _, _ = lbm.macros(corrected, params)
        corrected_physical_momentum = np.sum(
            params.density(corrected_phi)[..., None] * corrected_velocity,
            axis=(0, 1),
        )

        self.assertTrue(correction.applied)
        np.testing.assert_allclose(
            corrected_momentum, raw_momentum, rtol=0.0, atol=2e-14
        )
        self.assertAlmostEqual(correction.mass_residual, 0.0, places=12)
        np.testing.assert_allclose(
            corrected_physical_momentum,
            raw_physical_momentum,
            rtol=0.0,
            atol=2e-11,
        )

    def test_limited_profile_substep_preserves_bounds_and_phase_mass(self):
        y, x = np.indices((8, 8), dtype=np.float64)
        radius = np.sqrt((x - 4.0) ** 2 + (y - 4.0) ** 2)
        phi = 0.9999 * np.tanh((3.0 - radius) / 1.2)
        params = lbm.LBMParameters(profile_correction_width=4.0)

        corrected, _flux_x, _flux_y = lbm._advance_profile_flux_correction(
            phi, params, 4.0
        )

        self.assertGreaterEqual(float(np.min(corrected)), -1.0)
        self.assertLessEqual(float(np.max(corrected)), 1.0)
        self.assertAlmostEqual(float(np.sum(corrected) - np.sum(phi)), 0.0, places=12)

    def test_profile_correction_cannot_be_combined_with_global_projection(self):
        with self.assertRaises(ValueError):
            lbm.LBMParameters(
                phase_bounds_policy="mass_conservative_l2",
                profile_correction_width=4.0,
            )
        with self.assertRaises(ValueError):
            lbm.LBMParameters(profile_correction_width=0.0)


if __name__ == "__main__":
    unittest.main()
