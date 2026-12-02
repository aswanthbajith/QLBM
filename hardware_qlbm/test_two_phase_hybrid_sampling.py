"""Pure NumPy checks for finite-shot population moment reconciliation."""
import unittest

import numpy as np

import two_phase_lbm as lbm
import two_phase_qiskit_hybrid as hybrid


class TestHybridSampleReconciliation(unittest.TestCase):
    def test_reconciliation_restores_conserved_global_moments(self):
        rng = np.random.default_rng(20261202)
        for ny, nx in ((4, 4), (8, 8)):
            with self.subTest(grid=(ny, nx)):
                flow_target = rng.normal(size=(ny, nx, 9))
                phase_target = rng.normal(size=(ny, nx, 9))
                flow_sample = flow_target + 0.02 * rng.normal(size=flow_target.shape)
                phase_sample = phase_target + 0.02 * rng.normal(size=phase_target.shape)
                target_phase_mass = float(np.sum(phase_target))
                target_flow_sum = float(np.sum(flow_target))
                target_flow_momentum = np.sum(
                    np.einsum("...i,id->...d", flow_target, lbm.C), axis=(0, 1)
                )

                flow, phase, report = hybrid.reconcile_global_moments(
                    flow_sample,
                    phase_sample,
                    target_phase_mass=target_phase_mass,
                    target_flow_population_sum=target_flow_sum,
                    target_flow_momentum=target_flow_momentum,
                )

                self.assertAlmostEqual(float(np.sum(phase)), target_phase_mass, places=12)
                self.assertAlmostEqual(float(np.sum(flow)), target_flow_sum, places=12)
                actual_momentum = np.sum(
                    np.einsum("...i,id->...d", flow, lbm.C), axis=(0, 1)
                )
                np.testing.assert_allclose(actual_momentum, target_flow_momentum, atol=2e-12)
                self.assertLess(report["final_max_global_moment_residual"], 2e-12)
                self.assertGreater(np.max(np.abs(flow - flow_target)), 0.0)
                self.assertGreater(np.max(np.abs(phase - phase_target)), 0.0)


if __name__ == "__main__":
    unittest.main()
