"""Optional Qiskit checks for 10-qubit signed D2Q9 topology compilation."""
import importlib.util
import unittest

import numpy as np

import two_phase_lbm as lbm
import two_phase_qiskit_streaming_compile as qiskit_streaming
import two_phase_qiskit_topology_validation as topology
import two_phase_quantum_streaming as transport
from two_phase_quantum_streaming_validation import initial_state


HAS_QISKIT = importlib.util.find_spec("qiskit") is not None


@unittest.skipUnless(HAS_QISKIT, "Qiskit is optional; use the documented SDK environment")
class TestTwoPhaseSyntheticTopology(unittest.TestCase):
    def test_graphs_and_layouts_cover_the_ten_qubit_register(self):
        expected_nodes = set(range(transport.N_QUBITS))
        for edges in topology.TOPOLOGY_EDGES.values():
            for source, target in edges:
                self.assertIn(source, expected_nodes)
                self.assertIn(target, expected_nodes)
                self.assertIn((target, source), edges)
        for layout in topology.LAYOUTS.values():
            if layout is not None:
                self.assertEqual(sorted(layout), list(range(transport.N_QUBITS)))

    def test_grid_axis_paired_streaming_matches_logical_probabilities(self):
        state, params = initial_state()
        collided = lbm.collide(state, params)
        amplitudes, _normalization = transport.encode_signed_populations(
            collided.flow, collided.phase
        )
        logical = qiskit_streaming.build_circuit(
            amplitudes, transport.periodic_streaming_gates()
        )
        compiled = topology._transpile(
            logical, topology="grid2x5", layout="axis_paired"
        )
        topology._check_connectivity(compiled, "grid2x5")
        actual = topology._aligned_probabilities(compiled)
        expected = np.abs(transport.apply_streaming(amplitudes)) ** 2

        self.assertEqual(compiled.num_qubits, transport.N_QUBITS)
        self.assertLessEqual(float(np.max(np.abs(actual - expected))), 2e-8)
        self.assertEqual(topology._metrics(compiled)["cx_count"], compiled.count_ops()["cx"])

    def test_8x8_qiskit_statevector_matches_generalized_logical_streaming(self):
        from qiskit.quantum_info import Statevector

        layout = transport.GridLayout(nx=8, ny=8)
        state, params = initial_state(layout.shape)
        collided = lbm.collide(state, params)
        amplitudes, _normalization = transport.encode_signed_populations(
            collided.flow, collided.phase
        )
        gates = transport.periodic_streaming_gates(layout)
        circuit = qiskit_streaming.build_circuit(amplitudes, gates)
        actual = np.abs(Statevector.from_instruction(circuit).data) ** 2
        expected = np.abs(
            transport.apply_streaming(amplitudes, gates, layout)
        ) ** 2

        self.assertEqual(circuit.num_qubits, 12)
        self.assertLessEqual(
            float(np.max(np.abs(actual - expected))),
            2e-8,
        )


if __name__ == "__main__":
    unittest.main()
