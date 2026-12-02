"""Optional Qiskit checks for 12-qubit 8x8 synthetic-topology synthesis."""
import importlib.util
import unittest

import numpy as np

import two_phase_qiskit_scaled_topology_validation as topology
import two_phase_quantum_streaming as transport


HAS_QISKIT = importlib.util.find_spec("qiskit") is not None


@unittest.skipUnless(HAS_QISKIT, "Qiskit is optional; use the documented SDK environment")
class TestScaledSyntheticTopology(unittest.TestCase):
    def test_graphs_and_layouts_cover_the_twelve_qubit_register(self):
        expected_nodes = set(range(transport.GridLayout(nx=8, ny=8).n_qubits))
        for edges in topology.TOPOLOGY_EDGES.values():
            nodes = {node for edge in edges for node in edge}
            self.assertEqual(nodes, expected_nodes)
            for source, target in edges:
                self.assertIn((target, source), edges)
        for layout in topology.LAYOUTS.values():
            if layout is not None:
                self.assertEqual(sorted(layout), sorted(expected_nodes))

    def test_all_synthetic_routes_preserve_streamed_probabilities(self):
        layout = transport.GridLayout(nx=8, ny=8)
        angles = topology._probe_angles()
        source = topology._probe_circuit(angles)
        amplitudes = topology._probe_amplitudes(angles)
        gates = transport.periodic_streaming_gates(layout)
        expected = np.abs(transport.apply_streaming(amplitudes, gates, layout)) ** 2

        for graph in topology.TOPOLOGY_EDGES:
            for initial_layout in topology.LAYOUTS:
                with self.subTest(graph=graph, layout=initial_layout):
                    compiled = topology._transpile(
                        source, topology=graph, layout=initial_layout
                    )
                    topology._check_connectivity(compiled, graph)
                    actual = topology._aligned_probabilities(compiled)
                    self.assertEqual(compiled.num_qubits, layout.n_qubits)
                    self.assertLessEqual(
                        float(np.max(np.abs(actual - expected))),
                        topology.PROBABILITY_TOLERANCE,
                    )
                    self.assertGreater(topology._metrics(compiled)["cx_count"], 0)


if __name__ == "__main__":
    unittest.main()
