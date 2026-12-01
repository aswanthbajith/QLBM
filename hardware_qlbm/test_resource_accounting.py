"""Standard-library checks for compact-register and logical-cost accounting."""
import unittest

import resource_accounting as ra


class TestResourceAccounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = ra.build_report()
        cls.rows = {(row["model"], row["grid"]): row for row in cls.report["cases"]}

    def test_two_bit_baseline_and_compact_register_widths(self):
        self.assertEqual(self.rows[("D1Q3", "4")]["two_bit_per_population_baseline_bits"], 48)
        self.assertEqual(self.rows[("D1Q3", "4")]["compact_system_qubits"], 5)
        self.assertEqual(self.rows[("D1Q3", "8")]["two_bit_per_population_baseline_bits"], 96)
        self.assertEqual(self.rows[("D1Q3", "8")]["compact_system_qubits"], 6)
        self.assertEqual(self.rows[("D2Q9", "4x4")]["two_bit_per_population_baseline_bits"], 576)
        self.assertEqual(self.rows[("D2Q9", "4x4")]["compact_system_qubits"], 9)
        self.assertEqual(self.rows[("D2Q9", "8x8")]["two_bit_per_population_baseline_bits"], 2304)
        self.assertEqual(self.rows[("D2Q9", "8x8")]["compact_system_qubits"], 11)

    def test_large_cases_are_explicitly_theoretical(self):
        for model, grid in (("D1Q3", "16"), ("D1Q3", "32"), ("D2Q9", "16x16"), ("D2Q9", "32x32")):
            self.assertEqual(self.rows[(model, grid)]["end_to_end_status"], "Not implemented")
        self.assertEqual(self.rows[("D2Q9", "16x16")]["two_bit_per_population_baseline_bits"], 9216)
        self.assertEqual(self.rows[("D2Q9", "32x32")]["two_bit_per_population_baseline_bits"], 36864)

    def test_implemented_whole_step_components_include_ancillas_and_measurement(self):
        d1, d2 = self.report["implemented_one_step_component_costs"]
        self.assertEqual((d1["system_qubits"], d1["collision_environment_qubits"], d1["total_qubits"]), (5, 2, 7))
        self.assertEqual((d1["state_preparation_gates"], d1["collision_channel_gates"], d1["streaming_and_boundary_gates"]), (23, 23, 4))
        self.assertEqual((d2["system_qubits"], d2["collision_environment_qubits"], d2["streaming_work_qubits"], d2["total_qubits"]), (9, 4, 4, 17))
        self.assertEqual((d2["state_preparation_gates"], d2["collision_channel_gates"], d2["streaming_and_boundary_gates"]), (233, 88, 42))
        self.assertEqual(d2["measurement_bits_if_all_registers_read"], 17)

    def test_report_refuses_overclaiming_equivalent_precision_or_advantage(self):
        self.assertIn("not equivalent precision", self.report["baseline_definition"])
        self.assertIn("does not establish practical quantum advantage", self.report["accounting_limits"]["advantage_claim"])


if __name__ == "__main__":
    unittest.main()
