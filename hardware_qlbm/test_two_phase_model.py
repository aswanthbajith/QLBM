"""Tests for the explicit local D2Q9 mixture model components."""
import unittest

import numpy as np

import two_phase_model as model


def equilibrium_field(ratio: float, shape: tuple[int, int] = (4, 4)) -> np.ndarray:
    ny, nx = shape
    spatial = np.arange(ny * nx, dtype=np.float64).reshape(ny, nx)
    factor = 0.9 + 0.2 * spatial / max(1, ny * nx - 1)
    rho = np.stack((ratio * factor, factor), axis=-1)
    velocity = np.empty((ny, nx, 2, 2), dtype=np.float64)
    velocity[:, :, 0, :] = (0.035, -0.018)
    velocity[:, :, 1, :] = (-0.012, 0.027)
    result = np.empty((ny, nx, 9, 2), dtype=np.float64)
    for phase in range(2):
        result[..., phase] = model.equilibrium(rho[..., phase], velocity[..., phase, :])
    return result


class TestTwoPhaseModel(unittest.TestCase):
    def test_local_d2q9_collision_matches_independent_scalar_reference(self):
        for ratio in (1.0, 10.0, 100.0, 1000.0 / 1.2):
            source = equilibrium_field(ratio)
            for omega in ((0.25, 0.4), (0.5, 0.75), (1.0, 1.0)):
                result = model.collide_local(source, omega=omega, drag=0.35)
                reference = model.scalar_reference(source, omega=omega, drag=0.35)
                np.testing.assert_allclose(result, reference, rtol=2e-13, atol=2e-13)
                self.assertGreaterEqual(float(np.min(result)), 0.0)
                source_rho, source_j = model.moments(source)
                result_rho, result_j = model.moments(result)
                np.testing.assert_allclose(result_rho, source_rho, rtol=2e-13, atol=2e-13)
                np.testing.assert_allclose(result_j.sum(axis=-2), source_j.sum(axis=-2), atol=3e-13)

    def test_drag_contracts_relative_velocity_and_dissipates_kinetic_energy(self):
        source = equilibrium_field(10.0, shape=(1, 1))
        density, momentum = model.moments(source)
        velocities = momentum / density[..., :, None]
        relative_before = velocities[..., 0, :] - velocities[..., 1, :]
        before_energy = 0.5 * np.sum(density[..., :, None] * velocities * velocities)
        after = model.collide_local(source, omega=(1.0, 1.0), drag=0.4)
        density_after, momentum_after = model.moments(after)
        velocity_after = momentum_after / density_after[..., :, None]
        relative_after = velocity_after[..., 0, :] - velocity_after[..., 1, :]
        np.testing.assert_allclose(relative_after, 0.6 * relative_before, rtol=1e-12, atol=1e-14)
        after_energy = 0.5 * np.sum(density_after[..., :, None] * velocity_after * velocity_after)
        self.assertLess(float(after_energy), float(before_energy))
        np.testing.assert_allclose(momentum_after.sum(axis=-2), momentum.sum(axis=-2), atol=1e-13)

    def test_mass_and_volume_fractions_use_reference_densities(self):
        alpha = np.array((0.1, 0.5, 0.9))
        refs = (1000.0, 1.2)
        rho = np.stack((refs[0] * alpha, refs[1] * (1.0 - alpha)), axis=-1)
        mass_fraction, volume_fraction = model.phase_fractions(rho, refs)
        np.testing.assert_allclose(volume_fraction, alpha, rtol=1e-14, atol=1e-14)
        self.assertGreater(float(mass_fraction[1]), 0.99)
        self.assertGreater(float(mass_fraction[2]), 0.99)
        self.assertAlmostEqual(float(model.mixture_pressure(rho)[1]), float(rho[1].sum() / 3.0))

    def test_relaxation_to_viscosity_mapping_and_domain(self):
        nu = model.viscosity((1.0, 0.5))
        np.testing.assert_allclose(nu, (1.0 / 6.0, 1.0 / 2.0))
        with self.assertRaises(ValueError):
            model.viscosity((1.5, 0.8))

    def test_uniform_free_energy_phase_field_has_no_capillary_gradient(self):
        alpha = np.full((4, 4), 0.35)
        mu, pressure_tensor, gradient = model.free_energy_pressure_tensor(
            alpha, total_density=2.0, bulk_strength=0.1, gradient_strength=0.02
        )
        expected_mu = 0.05 * 0.35 * 0.65 * (1.0 - 0.70)
        np.testing.assert_allclose(mu, expected_mu, atol=1e-15)
        np.testing.assert_allclose(gradient, 0.0, atol=1e-15)
        np.testing.assert_allclose(pressure_tensor[..., 0, 1], 0.0, atol=1e-15)
        np.testing.assert_allclose(pressure_tensor[..., 0, 0], pressure_tensor[..., 1, 1], atol=1e-15)
        self.assertTrue(np.isfinite(pressure_tensor).all())

    def test_invalid_parameter_and_negative_drag_target_are_rejected(self):
        source = equilibrium_field(1.0, shape=(1, 1))
        with self.assertRaises(ValueError):
            model.collide_local(source, omega=(0.0, 0.8), drag=0.2)
        with self.assertRaises(ValueError):
            model.collide_local(source, omega=(0.5, 0.5), drag=1.5)


if __name__ == "__main__":
    unittest.main()
