"""Tests for the ideal finite-shot phase-normalization comparison."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import phase_balance_study as study


class TestPhaseBalanceStudy(unittest.TestCase):
    def test_normalizations_are_probability_distributions_and_decode(self):
        for ratio in study.DENSITY_RATIOS:
            populations, masses = study.make_profile(ratio)
            for mode in ("global", "phase_balanced"):
                probability = study.encode(populations, masses, mode)
                self.assertAlmostEqual(float(probability.sum()), 1.0, places=14)
                decoded = study.decode(probability * 8192, masses, mode, 8192)
                np.testing.assert_allclose(decoded, populations, rtol=2e-14, atol=1e-13)
            balanced = study.encode(populations, masses, "phase_balanced")
            np.testing.assert_allclose(balanced.sum(axis=(0, 1)), (0.5, 0.5), atol=1e-14)

    def test_density_contrast_changes_global_but_not_balanced_gas_probability(self):
        for ratio in study.DENSITY_RATIOS:
            populations, masses = study.make_profile(ratio)
            global_prob = study.encode(populations, masses, "global")
            balanced_prob = study.encode(populations, masses, "phase_balanced")
            self.assertAlmostEqual(float(global_prob[:, :, 1].sum()), 1.0 / (ratio + 1.0), places=14)
            self.assertAlmostEqual(float(balanced_prob[:, :, 1].sum()), 0.5, places=14)

    def test_sampling_is_reproducible_and_retains_raw_gas_counts(self):
        first = study.simulate_case(100.0, "global", shots=8192, replicates=32, seed=90210)
        second = study.simulate_case(100.0, "global", shots=8192, replicates=32, seed=90210)
        np.testing.assert_array_equal(first["raw_counts"], second["raw_counts"])
        np.testing.assert_array_equal(first["gas_shots"], second["gas_shots"])
        self.assertTrue(np.all(first["raw_counts"].sum(axis=(1, 2, 3)) == 8192))
        self.assertFalse(first["phase_mass_is_rescaled_after_measurement"])

    def test_balanced_mode_increases_rare_phase_samples(self):
        for ratio in study.DENSITY_RATIOS:
            global_case = study.simulate_case(ratio, "global", shots=8192, replicates=32, seed=33)
            balanced_case = study.simulate_case(ratio, "phase_balanced", shots=8192, replicates=32, seed=33)
            if ratio == 1.0:
                self.assertEqual(balanced_case["expected_gas_shots"], global_case["expected_gas_shots"])
            else:
                self.assertGreater(balanced_case["expected_gas_shots"], global_case["expected_gas_shots"])
            self.assertAlmostEqual(
                balanced_case["gas_mass_relative_error_theoretical_sigma"],
                1.0 / np.sqrt(8192),
                places=14,
            )

    def test_pooled_wilson_interval_uses_observed_replicate_counts(self):
        result = study.simulate_case(100.0, "global", shots=2048, replicates=32, seed=90211)
        observed = int(result["gas_shots"].sum())
        trials = 2048 * 32
        self.assertAlmostEqual(
            result["observed_pooled_gas_count_probability"], observed / trials, places=15
        )
        self.assertEqual(
            result["observed_pooled_gas_count_probability_95pct_wilson"],
            list(study.wilson(observed, trials)),
        )

    def test_output_is_non_overwriting_and_contains_raw_data(self):
        with tempfile.TemporaryDirectory(prefix="qlbm-phase-balance-") as temporary:
            output = Path(temporary) / "study"
            report = study.run_study(output, shots=512, replicates=4, seed=9)
            self.assertEqual(len(report["sampling"]["cases"]), 8)
            with np.load(output / "phase_balance_counts.npz", allow_pickle=False) as data:
                self.assertEqual(data["raw_counts"].shape, (8, 4, 4, 3, 2))
            with self.assertRaises(FileExistsError):
                study.run_study(output, shots=512, replicates=4, seed=9)


if __name__ == "__main__":
    unittest.main()
