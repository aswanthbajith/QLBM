"""Standard-library tests for the five-qubit transport readiness suite."""
import unittest
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

import qpu_transport as qt


class TestQPUTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs, cls.report, cls.arrays = qt.prepare_suite()

    def test_all_basis_mappings_invalid_codes_and_inverse(self):
        checks = self.report["exact_streaming_checks"]
        self.assertEqual(checks["all_five_qubit_basis_states_checked"], 32)
        self.assertEqual(checks["valid_d1q3_basis_states_checked"], 24)
        self.assertEqual(checks["invalid_direction_basis_states_checked"], 8)
        self.assertTrue(checks["single_step_inverse_checked_on_all_basis_states"])
        self.assertTrue(checks["four_periodic_steps_identity_checked_on_all_basis_states"])
        self.assertEqual(checks["valid_complex_superposition_steps_checked"], 4)
        self.assertLessEqual(checks["valid_complex_superposition_max_amplitude_error"], 1e-15)

    def test_twelve_five_qubit_cases_cover_three_masses_and_zero_to_three_steps(self):
        self.assertEqual(len(self.specs), 12)
        self.assertEqual({spec["steps"] for spec in self.specs}, {0, 1, 2, 3})
        self.assertEqual({spec["scenario"] for spec in self.specs}, {scenario["name"] for scenario in qt.SCENARIOS})
        self.assertTrue(all(spec["qubits"] == 5 and spec["measurement_bits"] == 5 for spec in self.specs))

    def test_phase_balanced_encoding_preserves_external_mass_scales(self):
        for scenario in qt.SCENARIOS:
            populations = qt.make_populations(scenario["phase_masses"])
            masses = populations.sum(axis=(0, 1))
            encoded = qt.e.encode(qt.c.flat1(populations), balanced=True)
            self.assertAlmostEqual(float(encoded[0::2].sum()), 0.5, places=14)
            self.assertAlmostEqual(float(encoded[1::2].sum()), 0.5, places=14)
            decoded = qt.c.unflat1(qt.e.decode(encoded, masses, balanced=True))
            np.testing.assert_allclose(decoded, populations, rtol=1e-13, atol=1e-13)

    def test_each_gate_distribution_matches_independent_reference(self):
        self.assertLessEqual(self.report["max_probability_abs_error_vs_classical_reference"], 2e-14)
        self.assertLessEqual(self.report["max_population_abs_error_after_physical_mass_decode"], 2e-12)
        self.assertLessEqual(self.report["max_total_variation_distance"], 2e-14)
        np.testing.assert_allclose(
            self.arrays["quantum_probabilities"],
            self.arrays["classical_reference_probabilities"],
            rtol=1e-12,
            atol=2e-14,
        )

    def test_large_contrast_sampling_cost_is_quantified(self):
        result = qt.sampling_design()
        self.assertGreater(result["expected_balanced_gas_counts"], result["expected_natural_gas_counts"])
        self.assertGreater(
            result["minimum_shots_for_5pct_relative_95pct_wilson_halfwidth_natural_gas"],
            result["minimum_shots_for_5pct_relative_95pct_wilson_halfwidth_phase_balanced"],
        )

    def test_count_analysis_retains_raw_shots_and_reports_uncertainty(self):
        spec = self.specs[0]
        ideal = np.asarray(spec["ideal_probability"])
        counts = np.rint(ideal * 20000).astype(np.int64)
        if counts.sum() == 0:
            self.fail("test distribution unexpectedly had zero counts")
        analysis = qt.analyze_counts(counts, spec)
        self.assertEqual(analysis["shots"], int(counts.sum()))
        self.assertEqual(len(analysis["marginal_counts"]), 32)
        self.assertEqual(len(analysis["per_basis_probability_pointwise_95pct_wilson_intervals"]), 32)
        self.assertEqual(len(analysis["phase_mass_pointwise_95pct_wilson_intervals"]), 2)
        self.assertGreaterEqual(analysis["invalid_probability"], 0.0)
        self.assertGreaterEqual(analysis["squared_bhattacharyya_fidelity_vs_ideal"], 0.0)
        self.assertLessEqual(analysis["squared_bhattacharyya_fidelity_vs_ideal"], 1.0)
        self.assertEqual(len(analysis["phase_mass_abs_error_vs_classical_reference"]), 2)
        self.assertEqual(len(analysis["phase_momenta_vs_classical_reference"]["absolute_error"]), 2)
        self.assertEqual(len(analysis["phase_momentum_pointwise_95pct_normal_intervals"]), 2)
        self.assertLessEqual(
            analysis["mixture_momentum_pointwise_95pct_normal_interval"][0],
            analysis["mixture_momentum_pointwise_95pct_normal_interval"][1],
        )

    def test_count_analysis_keeps_invalid_shots_and_uses_physical_momentum_scale(self):
        spec = next(spec for spec in self.specs if spec["scenario"] == "mixed_equal_phase_mass" and spec["steps"] == 0)
        counts = np.zeros(32, dtype=np.int64)
        counts[4] = 900  # x=0, right-moving liquid
        counts[7] = 100  # invalid direction, gas; retained in the shot denominator
        analysis = qt.analyze_counts(counts, spec)

        self.assertEqual(analysis["shots"], 1000)
        self.assertAlmostEqual(analysis["invalid_probability"], 0.1)
        np.testing.assert_allclose(
            analysis["decoded_phase_masses_without_postselection_renormalization"],
            [1.8, 0.0],
        )
        np.testing.assert_allclose(
            analysis["phase_momenta_vs_classical_reference"]["observed"],
            [1.8, 0.0],
        )
        self.assertAlmostEqual(
            analysis["mixture_momentum_vs_classical_reference"]["observed"],
            1.8,
        )
        self.assertIn("empirical per-shot multinomial variance", analysis["momentum_interval_method"])

    def test_vti_frames_are_only_saved_integer_step_states(self):
        with tempfile.TemporaryDirectory(prefix="qlbm-vti-check-") as temporary:
            output = Path(temporary)
            qt._write_vti_series(output, self.arrays)
            series_path = output / "vti" / "series.pvd"
            tree = ET.parse(series_path)
            datasets = tree.findall("./Collection/DataSet")
            self.assertEqual(len(datasets), 12)
            for dataset in datasets:
                self.assertIn(dataset.attrib["timestep"], {"0", "1", "2", "3"})
                self.assertTrue((series_path.parent / dataset.attrib["file"]).is_file())
            self.assertEqual(len(list((series_path.parent).glob("*.vti"))), 12)

    def test_default_repeat_uses_new_directory_instead_of_overwriting(self):
        with tempfile.TemporaryDirectory(prefix="qlbm-output-check-") as temporary:
            output = Path(temporary) / "results"
            output.mkdir()
            (output / "preserve.txt").write_text("existing")
            next_output = qt._next_default_output(output)
            self.assertNotEqual(next_output, output)
            self.assertFalse(next_output.exists())
            self.assertEqual((output / "preserve.txt").read_text(), "existing")

    def test_complete_offline_export_and_explicit_overwrite_guard(self):
        with tempfile.TemporaryDirectory(prefix="qlbm-export-check-") as temporary:
            output = Path(temporary) / "export"
            qt._write_offline_artifacts(output, self.specs, self.report, self.arrays)
            for name in ("logical_circuits.json", "transport_dataset.npz", "validation.csv", "validation.json", "README.md"):
                self.assertTrue((output / name).is_file())
            self.assertNotIn(b"\r", (output / "validation.csv").read_bytes())
            self.assertEqual(len(list((output / "vti").glob("*.vti"))), 12)
            saved_report = (output / "validation.json").read_text()
            with self.assertRaises(FileExistsError):
                qt._write_offline_artifacts(output, self.specs, self.report, self.arrays)
            self.assertEqual((output / "validation.json").read_text(), saved_report)


if __name__ == "__main__":
    unittest.main()
