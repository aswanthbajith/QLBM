"""Tests for synthetic-topology Qiskit transpilation and layout alignment."""
import importlib.util
import unittest

import numpy as np

import qpu_compile as generic
import topology_compile as topology


HAS_QISKIT = importlib.util.find_spec("qiskit") is not None


@unittest.skipUnless(HAS_QISKIT, "Qiskit is an optional dependency; use qpu-requirements.txt")
class TestSyntheticTopologyCompilation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (_report, cls.logical, _generic, cls.stateprep,
         _generic_stateprep, cls.specs) = generic.compile_suite()

    def test_graphs_are_bidirectional_and_layouts_are_permutations(self):
        self.assertEqual(len(topology.TOPOLOGY_EDGES["line5"]), 8)
        self.assertEqual(len(topology.TOPOLOGY_EDGES["ring5"]), 10)
        for edges in topology.TOPOLOGY_EDGES.values():
            for left, right in edges:
                self.assertIn((right, left), edges)
        for layout in topology.LAYOUTS.values():
            if layout is not None:
                self.assertEqual(sorted(layout), list(range(5)))

    def test_constrained_transpilation_preserves_probability_and_uses_graph_edges(self):
        index = 3  # three uninterrupted streaming steps in the first scenario
        for graph in ("line5", "ring5"):
            compiled = topology.transpile_one(
                self.stateprep[index],
                topology=graph,
                layout="position_and_velocity_adjacent",
            )
            actual = topology.probabilities_in_logical_order(compiled)
            expected = np.asarray(self.specs[index]["ideal_probability"], dtype=np.float64)
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
            topology.assert_two_qubit_connectivity(compiled, graph)
            metrics = topology._record_metrics(compiled)
            self.assertEqual(metrics["width_qubits"], 5)
            self.assertEqual(metrics["measurement_count"], 5)
            self.assertEqual(metrics["two_qubit_gate_names"], ["cx"])
            self.assertEqual(len(compiled.layout.final_index_layout()), 5)

    def test_sabre_layout_is_recorded_and_statevector_remains_equivalent(self):
        index = 3
        compiled = topology.transpile_one(
            self.logical[index],
            topology="line5",
            layout="sabre_automatic",
        )
        actual = topology.probabilities_in_logical_order(compiled)
        expected = np.asarray(self.specs[index]["ideal_probability"], dtype=np.float64)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        self.assertEqual(len(compiled.layout.initial_layout.get_virtual_bits()), 5)
        topology.assert_two_qubit_connectivity(compiled, "line5")


if __name__ == "__main__":
    unittest.main()
