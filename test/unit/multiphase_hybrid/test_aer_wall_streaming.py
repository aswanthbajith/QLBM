"""Verification of the full-tank Aer backend and feedback path."""
import numpy as np
import pytest

pytest.importorskip("qiskit_aer")

from examples.two_phase_dam_break import initial_tank, run_case
from qlbm.multiphase_hybrid import phase_tag_streaming
from qlbm.multiphase_hybrid.aer_wall_streaming import (
    DATA_QUBITS,
    GATES,
    AerWallStreamer,
)
from qlbm.multiphase_hybrid.wall_streaming import wall_operator


def test_gate_labels_match_specular_wall():
    dest, _ = wall_operator(24, 48)
    labels = np.arange(1 << DATA_QUBITS, dtype=np.int64)
    expected = (8 * dest[:, None] + np.arange(8)).ravel()
    for target, mask, value in GATES:
        selected = (labels & (mask << 3)) == (value << 3)
        labels[selected] ^= 1 << (target + 3)
    np.testing.assert_array_equal(labels, expected)


def test_sequential_aer_does_not_use_numpy_streaming(monkeypatch):
    reference = run_case(4, 1, 0.00055, 0.68, mode="classical")

    def unexpected_wall_map(*args, **kwargs):
        pytest.fail("the Aer path must not use a NumPy streaming map")

    monkeypatch.setattr(phase_tag_streaming, "wall_operator", unexpected_wall_map)
    streamer = AerWallStreamer(threads=1)
    actual = run_case(4, 1, 0.00055, 0.68, mode="aer", aer_streamer=streamer)
    assert [row.step for row in streamer.steps] == [1, 2, 3, 4]
    assert all(row.auxiliary_probability == 0 for row in streamer.steps)
    np.testing.assert_allclose(actual[1], reference[1], atol=2e-13, rtol=0)
    np.testing.assert_array_equal(np.asarray(actual[2])[:, :2], np.asarray(reference[2])[:, :2])


def test_aer_uses_decoded_output_for_next_step(monkeypatch):
    tank, state = initial_tank(0.00055, 0.68)
    stream = AerWallStreamer(threads=1)
    inputs = []
    original = stream.advance

    def capture(tank, state):
        inputs.append(state)
        out = original(tank, state)
        outputs.append(out)
        return out

    outputs = []
    monkeypatch.setattr(stream, "advance", capture)
    run_case(3, 1, 0.00055, 0.68, mode="aer", aer_streamer=stream)
    assert inputs[1] is outputs[0]
    assert inputs[2] is outputs[1]
    np.testing.assert_array_equal(inputs[0].phase, state.phase)
    assert outputs[-1].step == 3


def test_corrupt_statevector_cannot_feed_next_step():
    from qlbm.multiphase_hybrid.aer_wall_streaming import TOTAL_QUBITS, _checked_statevector

    output = np.zeros(1 << TOTAL_QUBITS, dtype=complex)
    with pytest.raises(ArithmeticError, match="invalid statevector at step 2"):
        _checked_statevector(output[:-1], 2)
    with pytest.raises(ArithmeticError, match="non-unit statevector at step 2"):
        _checked_statevector(output, 2)
    output[-1] = 1
    with pytest.raises(ArithmeticError, match="auxiliary.*step 2"):
        _checked_statevector(output, 2)
    output[-1] = np.nan
    with pytest.raises(ArithmeticError, match="invalid statevector at step 2"):
        _checked_statevector(output, 2)


def test_audit_compares_every_population_at_every_step():
    from examples.audit_aer_dam_break import audit

    rows, report = audit(3, threads=1)
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert report["aer_executions"] == 3
    assert report["population_shape_yxq"] == [24, 48, 9]
    assert report["flow_population_max_abs"]["value"] < 2e-13
    assert report["phase_population_max_abs"]["value"] < 2e-13


def test_audit_catches_error_that_density_sum_would_miss(monkeypatch):
    from examples.audit_aer_dam_break import audit
    from qlbm.multiphase_hybrid.model import LBMState

    real_advance = AerWallStreamer.advance

    def corrupt_one_cell(self, tank, state):
        result = real_advance(self, tank, state)
        phase = result.phase.copy()
        phase[5, 5, 1] += 1e-8
        phase[5, 5, 2] -= 1e-8
        np.testing.assert_allclose(phase.sum(-1), result.phase.sum(-1), atol=1e-16, rtol=0)
        return LBMState(result.flow, phase, result.step)

    monkeypatch.setattr(AerWallStreamer, "advance", corrupt_one_cell)
    with pytest.raises(ArithmeticError, match="mismatch at step 1"):
        audit(2, threads=1)
