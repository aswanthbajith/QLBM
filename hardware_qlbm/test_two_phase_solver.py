"""Small-grid tests for the first complete periodic NSCH timestep."""
import unittest

import numpy as np

import two_phase_reference as reference
import two_phase_solver as solver


def smooth_state() -> solver.TwoPhaseState:
    y, x = np.indices((4, 4), dtype=np.float64)
    angle_x = 2.0 * np.pi * x / 4.0
    angle_y = 2.0 * np.pi * y / 4.0
    phi = 0.2 + 0.02 * np.cos(angle_x) * np.sin(angle_y)
    velocity = np.empty((4, 4, 2), dtype=np.float64)
    velocity[..., 0] = 0.01 * np.sin(angle_x) * np.cos(angle_y)
    velocity[..., 1] = -0.01 * np.cos(angle_x) * np.sin(angle_y)
    return solver.TwoPhaseState(phi, velocity, np.zeros((4, 4), dtype=np.float64))


class TestTwoPhaseSolver(unittest.TestCase):
    def test_discrete_capillary_stress_has_zero_net_periodic_force(self):
        y, x = np.indices((4, 4), dtype=np.float64)
        phi = (
            0.25
            + 0.22 * np.sin(2.0 * np.pi * x / 4.0)
            + 0.18 * np.cos(2.0 * np.pi * y / 4.0)
            + 0.1 * np.sin(2.0 * np.pi * (x + y) / 4.0)
        )
        force = solver.capillary_force(phi, solver.TwoPhaseParameters())
        self.assertGreater(float(np.max(np.abs(force))), 1e-8)
        np.testing.assert_allclose(np.sum(force, axis=(0, 1)), 0.0, atol=2e-15)

    def test_total_momentum_changes_only_by_periodic_body_force_impulse(self):
        state = smooth_state()
        params = solver.TwoPhaseParameters(
            rho_liquid=10.0,
            rho_gas=1.0,
            viscosity_liquid=0.05,
            viscosity_gas=0.07,
            mobility=0.001,
            bulk_energy=0.02,
            gradient_energy=0.005,
            dt=1e-5,
            gravity=(0.03, -0.01),
        )
        advanced, _ = solver.step(state, params)
        rho_before = solver.mixture_density(state.phi, params)
        rho_after = solver.mixture_density(advanced.phi, params)
        momentum_before = np.sum(rho_before[..., None] * state.velocity, axis=(0, 1)) * params.dx**2
        momentum_after = np.sum(rho_after[..., None] * advanced.velocity, axis=(0, 1)) * params.dx**2
        expected_impulse = (
            params.dt
            * np.sum(rho_before)
            * np.asarray(params.gravity, dtype=np.float64)
            * params.dx**2
        )
        np.testing.assert_allclose(
            momentum_after - momentum_before, expected_impulse, atol=2e-14
        )

    def test_high_density_static_drop_pressure_matches_diffuse_reference(self):
        dx = 0.5
        grid = 128
        radius = 12.0
        bulk_energy = 0.01
        gradient_energy = 0.0325
        interface_scale = np.sqrt(2.0 * gradient_energy / bulk_energy)
        y, x = np.indices((grid, grid), dtype=np.float64)
        x = (x - grid // 2) * dx
        y = (y - grid // 2) * dx
        radial_distance = np.hypot(x, y)
        phi = np.tanh((radius - radial_distance) / interface_scale)
        state = solver.TwoPhaseState(
            phi=phi,
            velocity=np.zeros(phi.shape + (2,), dtype=np.float64),
            pressure=np.zeros_like(phi),
        )
        params = solver.TwoPhaseParameters(
            rho_liquid=1000.0,
            rho_gas=1.2,
            viscosity_liquid=100.0,
            viscosity_gas=0.12,
            mobility=0.01,
            bulk_energy=bulk_energy,
            gradient_energy=gradient_energy,
            dx=dx,
            dt=1e-3 * dx**4,
            pressure_tolerance=1e-10,
        )

        advanced, diagnostics = solver.step(state, params)

        inside = radial_distance < radius - 3.0 * interface_scale
        outside = radial_distance > radius + 3.0 * interface_scale
        pressure_jump = float(
            np.mean(advanced.pressure[inside]) - np.mean(advanced.pressure[outside])
        )
        offset = np.linspace(
            -4.5 * interface_scale,
            7.0 * interface_scale,
            100_001,
            dtype=np.float64,
        )
        profile_derivative = -1.0 / (
            interface_scale * np.cosh(offset / interface_scale) ** 2
        )
        diffuse_pressure_reference = float(
            np.trapezoid(
                gradient_energy
                * profile_derivative**2
                / (radius + offset),
                offset,
            )
        )

        self.assertLess(
            abs(pressure_jump - diffuse_pressure_reference) / diffuse_pressure_reference,
            5e-5,
        )
        self.assertLess(
            float(np.max(np.linalg.norm(advanced.velocity, axis=-1))), 1e-10
        )
        self.assertLess(diagnostics.max_divergence, 1e-10)
        self.assertLessEqual(
            diagnostics.pressure_residual, params.pressure_tolerance * 1.1
        )
        self.assertLess(diagnostics.pressure_iterations, params.pressure_max_iterations)
        self.assertAlmostEqual(
            diagnostics.phase_mass_after, diagnostics.phase_mass_before, places=10
        )
        self.assertAlmostEqual(
            diagnostics.mixture_mass_after, diagnostics.mixture_mass_before, places=9
        )

    def test_chemical_potential_is_discrete_free_energy_variational_derivative(self):
        y, x = np.indices((4, 4), dtype=np.float64)
        phi = 0.2 + 0.08 * np.cos(2.0 * np.pi * x / 4.0) + 0.05 * np.sin(
            2.0 * np.pi * y / 4.0
        )
        direction = np.cos(2.0 * np.pi * (x + y) / 4.0) + 0.3 * np.sin(
            2.0 * np.pi * x / 4.0
        )
        params = solver.TwoPhaseParameters(
            bulk_energy=0.03,
            gradient_energy=0.007,
            dx=0.75,
        )
        epsilon = 1e-6
        finite_difference = (
            solver.free_energy(phi + epsilon * direction, params)
            - solver.free_energy(phi - epsilon * direction, params)
        ) / (2.0 * epsilon)
        variational_derivative = float(
            np.sum(solver.chemical_potential(phi, params) * direction) * params.dx**2
        )
        independent_energy = reference.free_energy(phi, params)
        self.assertAlmostEqual(solver.free_energy(phi, params), independent_energy, places=14)
        self.assertAlmostEqual(finite_difference, variational_derivative, delta=2e-10)

    def test_zero_velocity_cahn_hilliard_flow_dissipates_discrete_free_energy(self):
        y, x = np.indices((4, 4), dtype=np.float64)
        phi = 0.25 + 0.08 * np.cos(2.0 * np.pi * x / 4.0) + 0.04 * np.sin(
            2.0 * np.pi * y / 4.0
        )
        params = solver.TwoPhaseParameters(
            mobility=0.002,
            bulk_energy=0.03,
            gradient_energy=0.007,
            dx=0.75,
            dt=1e-6,
        )
        chemical_potential = solver.chemical_potential(phi, params)
        rhs = solver.phase_rhs(phi, np.zeros(phi.shape + (2,)), params)
        energy_rate = float(np.sum(chemical_potential * rhs) * params.dx**2)
        chemical_potential_gradient = solver.gradient(chemical_potential, params.dx)
        expected_rate = -params.mobility * float(
            np.sum(chemical_potential_gradient**2) * params.dx**2
        )
        self.assertLess(energy_rate, 0.0)
        self.assertAlmostEqual(energy_rate, expected_rate, delta=2e-13)

        state = solver.TwoPhaseState(phi, np.zeros(phi.shape + (2,)), np.zeros_like(phi))
        advanced, _ = solver.step(state, params)
        self.assertLess(solver.free_energy(advanced.phi, params), solver.free_energy(phi, params))

    def test_uniform_periodic_state_is_stationary(self):
        state = solver.TwoPhaseState(
            phi=np.full((4, 4), 0.3),
            velocity=np.broadcast_to(np.array((0.01, -0.02)), (4, 4, 2)).copy(),
            pressure=np.zeros((4, 4)),
        )
        params = solver.TwoPhaseParameters(
            rho_liquid=10.0,
            rho_gas=1.0,
            viscosity_liquid=0.08,
            viscosity_gas=0.06,
            mobility=0.001,
            bulk_energy=0.02,
            gradient_energy=0.01,
            dt=1e-4,
        )
        advanced, diagnostics = solver.step(state, params)
        np.testing.assert_allclose(advanced.phi, state.phi, atol=1e-14)
        np.testing.assert_allclose(advanced.velocity, state.velocity, atol=1e-13)
        self.assertLess(diagnostics.max_divergence, 1e-12)
        self.assertAlmostEqual(diagnostics.phase_mass_after, diagnostics.phase_mass_before, places=12)
        self.assertAlmostEqual(diagnostics.mixture_mass_after, diagnostics.mixture_mass_before, places=11)

    def test_complete_step_matches_independent_scalar_reference_on_4x4(self):
        state = smooth_state()
        density_pairs = ((1.0, 1.0), (10.0, 1.0), (100.0, 1.0), (1000.0, 1.2))
        for rho_liquid, rho_gas in density_pairs:
            with self.subTest(density_ratio=rho_liquid / rho_gas):
                params = solver.TwoPhaseParameters(
                    rho_liquid=rho_liquid,
                    rho_gas=rho_gas,
                    viscosity_liquid=0.1 * rho_liquid,
                    viscosity_gas=0.1 * rho_gas,
                    mobility=0.001,
                    bulk_energy=0.02,
                    gradient_energy=0.005,
                    dt=1e-5,
                )
                actual, diagnostics = solver.step(state, params)
                expected, reference_diagnostics = reference.step(state, params)
                np.testing.assert_allclose(
                    actual.phi, expected.phi, rtol=2e-11, atol=2e-12
                )
                np.testing.assert_allclose(
                    actual.velocity, expected.velocity, rtol=2e-9, atol=2e-11
                )
                np.testing.assert_allclose(
                    actual.pressure, expected.pressure, rtol=2e-8, atol=2e-9
                )
                self.assertLess(diagnostics.max_divergence, 1e-9)
                self.assertLess(diagnostics.pressure_residual, 1e-8)
                self.assertLess(reference_diagnostics.pressure_residual, 1e-8)
                self.assertAlmostEqual(
                    diagnostics.phase_mass_after,
                    diagnostics.phase_mass_before,
                    places=12,
                )
                self.assertAlmostEqual(
                    diagnostics.mixture_mass_after,
                    diagnostics.mixture_mass_before,
                    places=10,
                )

    def test_state_bound_is_enforced_without_clipping(self):
        state = solver.TwoPhaseState(
            phi=np.full((4, 4), 1.01),
            velocity=np.zeros((4, 4, 2)),
            pressure=np.zeros((4, 4)),
        )
        with self.assertRaises(ValueError):
            solver.step(state)

    def test_parameter_domains_are_checked(self):
        with self.assertRaises(ValueError):
            solver.TwoPhaseParameters(rho_liquid=0.0)
        with self.assertRaises(ValueError):
            solver.TwoPhaseParameters(mobility=-0.1)

    def test_scalar_reference_refuses_grids_larger_than_validation_gate(self):
        state = solver.TwoPhaseState(
            phi=np.zeros((5, 5)),
            velocity=np.zeros((5, 5, 2)),
            pressure=np.zeros((5, 5)),
        )
        with self.assertRaises(ValueError):
            reference.step(state)


if __name__ == "__main__":
    unittest.main()
