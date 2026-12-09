"""Check phase-tag streaming against the unchanged dam-break reference."""

import unittest

import numpy as np

from examples.two_phase_dam_break import initial_tank
from qlbm.multiphase_hybrid import model
from qlbm.multiphase_hybrid.phase_tag_streaming import (
    encode_phase_tags,
    phase_tagged_step,
    phase_tagged_stream,
)
from qlbm.multiphase_hybrid.wall_streaming import logical_stream, wall_operator


class PhaseTagStreamingTests(unittest.TestCase):
    def test_signed_populations_and_complements(self):
        rng = np.random.default_rng(42)
        post = model.LBMState(rng.normal(size=(4, 5, 9)), rng.normal(size=(4, 5, 9)), 0)
        out, gas, liquid = phase_tagged_stream(post)
        reference = logical_stream(post)
        np.testing.assert_allclose(out.flow, reference.flow, rtol=0, atol=2e-15)
        np.testing.assert_allclose(out.phase, reference.phase, rtol=0, atol=2e-15)
        np.testing.assert_allclose(gas + liquid, np.broadcast_to(model.W, gas.shape), atol=2e-15)
        self.assertTrue(np.any(gas < 0))
        self.assertTrue(np.any(liquid < 0))
        self.assertEqual(out.step, 1)

    def test_norm_and_reserved_channel(self):
        z = np.zeros((4, 4, 9))
        amplitudes, scale = encode_phase_tags(model.LBMState(z, z, 0))
        self.assertAlmostEqual(scale, 16.0)
        self.assertAlmostEqual(float(np.square(amplitudes).sum()), 1.0)
        self.assertFalse(np.any(amplitudes[:, 1]))
        self.assertFalse(np.any(amplitudes[..., 1]))

    def test_small_gate_circuit_with_tag_and_sign(self):
        from qiskit.quantum_info import Statevector
        from qlbm.multiphase_hybrid.wall_streaming import (
            optional_qiskit_circuit, tiny_wall_gates,
        )

        shape = (4, 4, 9)
        flow = np.zeros(shape)
        phase = np.zeros(shape)
        flow[1, 3, 3] = 0.3  # east at the right wall
        phase[1, 3, 3] = -0.5  # uses the sign bit in a phase channel
        amplitudes, _ = encode_phase_tags(model.LBMState(flow, phase, 0))
        bits, gates = tiny_wall_gates(4)
        after = Statevector(amplitudes.ravel()).evolve(
            optional_qiskit_circuit(bits, gates), qargs=list(range(3, 3 + bits))
        )
        expected = np.empty_like(amplitudes)
        dest, _ = wall_operator(4, 4)
        expected[dest] = amplitudes
        np.testing.assert_allclose(after.data, expected.ravel(), rtol=0, atol=1e-11)

    def test_walled_tank_agreement(self):
        tank, initial = initial_tank(0.00055, 0.68)
        classical, tagged = initial, initial
        for _ in range(6):
            classical = tank.step(classical)
            tagged = phase_tagged_step(tank, tagged)
            np.testing.assert_allclose(tagged.flow, classical.flow, rtol=0, atol=2e-12)
            np.testing.assert_allclose(tagged.phase, classical.phase, rtol=0, atol=2e-12)
