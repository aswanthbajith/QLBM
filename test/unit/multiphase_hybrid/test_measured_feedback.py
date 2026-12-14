"""Full tank regression checks for the measured path."""
import numpy as np
import pytest

from examples.two_phase_dam_break import initial_tank
from qlbm.multiphase_hybrid.measured_feedback import (
    MeasuredStreamer, measured_circuit, preparation_angles, reconstruct,
)
from qlbm.multiphase_hybrid.phase_tag_streaming import encode_phase_tags
from qlbm.multiphase_hybrid.wall_streaming import wall_operator


def test_gate_layout_and_probability_tree():
    _, state = initial_tank(0.00055, 0.68)
    amplitudes, _ = encode_phase_tags(state)
    engine = MeasuredStreamer(10**14, 17)
    circuit = measured_circuit(preparation_angles(amplitudes), engine.stream)
    assert circuit.count_ops()["measure"] == 19
    assert not {"set_statevector", "save_statevector", "initialize"} & circuit.count_ops().keys()
    weights = np.array([1.0])
    for depth in range(18):
        instruction = circuit.data[depth]
        assert [circuit.find_bit(q).index for q in instruction.qubits] == list(range(17-depth, 18))
        half = np.array(instruction.operation.params) / 2
        weights = np.column_stack((weights*np.cos(half), weights*np.sin(half))).ravel()
    np.testing.assert_allclose(weights, amplitudes.ravel(), atol=1e-14)
    expected, valid = wall_operator(24, 48)
    np.testing.assert_array_equal(engine.destinations[valid], expected[valid])


def test_count_feedback_and_reproducibility():
    tank, state = initial_tank(0.00055, 0.68)
    out = MeasuredStreamer(10**14, 42).advance(tank, state)
    repeated = MeasuredStreamer(10**14, 42).advance(tank, state)
    reference = tank.step(state)
    for name in ("phase", "flow"):
        measured = getattr(out, name)
        np.testing.assert_array_equal(measured, getattr(repeated, name))
        error = abs(measured - getattr(reference, name)).max()
        assert 0 < error < 1e-4
    assert abs(out.phase.sum() - state.phase.sum()) < 1e-9
    counts = np.zeros(2**18, dtype=np.int64)
    counts[2] = 1  # unused channel
    with pytest.raises(ArithmeticError):
        reconstruct(counts, 1, state, 1)


def test_external_histogram_on_the_full_tank():
    from qlbm.multiphase_hybrid.measured_feedback import unpack_counts, sample_counts

    tank, state = initial_tank(0.00055, 0.68)
    direct = MeasuredStreamer(10**14, 28)

    def provider(circuit, shots):
        raw = sample_counts(circuit, direct.destinations, shots, np.random.default_rng(28))
        return {format(i, "019b"): int(raw[i]) for i in np.flatnonzero(raw)}

    external = MeasuredStreamer(10**14, 0, count_provider=provider)
    a = direct.advance(tank, state)
    b = external.advance(tank, state)
    np.testing.assert_array_equal(a.phase, b.phase)
    np.testing.assert_array_equal(a.flow, b.flow)
    with pytest.raises(ArithmeticError):
        unpack_counts({"1" + "0"*18: 1}, 1)
    with pytest.raises(ArithmeticError):
        unpack_counts({"0"*19: 1}, 2)
