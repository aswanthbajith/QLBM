"""Optional SDK tests for local generic-basis QPU circuit compilation."""
import importlib.util
import unittest

import qpu_compile as compiler


HAS_QISKIT = importlib.util.find_spec("qiskit") is not None


@unittest.skipUnless(HAS_QISKIT, "Qiskit is an optional dependency; use qpu-requirements.txt")
class TestQPUCompile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.report, cls.logical, cls.transpiled, cls.stateprep,
         cls.transpiled_stateprep, cls.specs) = compiler.compile_suite()

    def test_all_twelve_scenarios_compile_without_mid_circuit_updates(self):
        self.assertEqual(len(self.logical), 12)
        self.assertEqual(len(self.transpiled), 12)
        self.assertEqual(len(self.stateprep), 12)
        self.assertEqual(len(self.transpiled_stateprep), 12)
        self.assertEqual(self.report["suite"]["case_count"], 12)
        self.assertFalse(self.report["suite"]["classical_updates_between_streaming_gates"])
        self.assertEqual({spec["steps"] for spec in self.specs}, {0, 1, 2, 3})

    def test_generic_basis_metrics_are_separate_from_hardware_metrics(self):
        compilation = self.report["compilation"]
        self.assertEqual(compilation["basis_gates"], ["rz", "sx", "x", "cx"])
        self.assertIsNone(compilation["coupling_map"])
        self.assertIsNone(compilation["physical_qubit_mapping"])
        self.assertFalse(compilation["routing_performed"])
        self.assertIsNone(compilation["target_native_two_qubit_gate_count"])
        for record in self.report["circuits"]:
            metrics = record["generic_basis_metrics"]
            alternative = record["stateprep_alternative_generic_basis_metrics"]
            self.assertGreater(metrics["gate_count_excluding_measurements"], 0)
            self.assertGreaterEqual(metrics["two_qubit_gate_count"], 0)
            self.assertGreaterEqual(metrics["depth_excluding_terminal_measurements"], 0)
            self.assertLessEqual(record["statevector_probability_max_abs_error"], 1e-12)
            self.assertTrue(set(metrics["operation_counts"]).issubset({"rz", "sx", "x", "cx", "measure"}))
            self.assertTrue(set(alternative["operation_counts"]).issubset({"rz", "sx", "x", "cx", "measure"}))
            self.assertLess(alternative["operation_counts"].get("cx", 0), metrics["operation_counts"].get("cx", 0))
            self.assertLessEqual(record["stateprep_alternative_probability_max_abs_error"], 1e-12)
            self.assertLessEqual(record["stateprep_alternative_amplitude_max_abs_error_after_global_phase"], 1e-12)

    def test_measurement_depth_is_reported_separately(self):
        metrics = self.report["circuits"][0]["generic_basis_metrics"]
        self.assertLessEqual(metrics["depth_excluding_terminal_measurements"], metrics["depth_including_measurements"])
        self.assertEqual(metrics["classical_bits"], 5)
        self.assertTrue(self.report["state_preparation_comparison"]["alternative_is_exact"])


if __name__ == "__main__":
    unittest.main()
