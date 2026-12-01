import numpy as np

import collision_increment as c
import finite_shot_increment as fs


def test_finite_shot_feedback_reproducible_and_positive():
    initial = c.example(seed=8, ratio=10.0)
    reference = fs.reference_history(initial, (0.7, 0.9), True, 2)
    first = fs.one_feedback_run(
        initial,
        reference,
        shots=1024,
        seed=23,
        omega=(0.7, 0.9),
        coupled=True,
        mode="phase_constrained",
    )
    second = fs.one_feedback_run(
        initial,
        reference,
        shots=1024,
        seed=23,
        omega=(0.7, 0.9),
        coupled=True,
        mode="phase_constrained",
    )
    np.testing.assert_array_equal(first["used_populations"], second["used_populations"])
    assert first["used_populations"].shape == (3, 4, 3, 2)
    assert first["raw_populations"].shape == (2, 4, 3, 2)
    assert np.min(first["used_populations"]) >= 0.0
    expected_masses = np.broadcast_to(initial.sum(axis=(0, 1)), (3, 2))
    np.testing.assert_allclose(
        first["used_populations"].sum(axis=(1, 2)),
        expected_masses,
        atol=1e-12,
    )


def test_raw_feedback_preserves_measurement_counts_without_rescaling():
    initial = c.example(seed=8, ratio=10.0)
    reference = fs.reference_history(initial, (0.7, 0.9), True, 1)
    result = fs.one_feedback_run(
        initial,
        reference,
        shots=2048,
        seed=29,
        omega=(0.7, 0.9),
        coupled=True,
        mode="raw_scale",
    )
    assert result["phase_counts"].shape == (1, 2)
    assert int(result["phase_counts"].sum()) == 2048
    assert result["invalid_probability"][0] == 0.0
    np.testing.assert_array_equal(result["correction_factors"], np.ones((1, 2)))


def test_finite_shot_system_marginal_matches_exact_channel():
    initial = c.example(seed=8, ratio=10.0)
    joint, marginal, masses = fs.exact_joint_probabilities(initial, (0.7, 0.9), True)
    np.testing.assert_allclose(joint.sum(), 1.0, atol=1e-13)
    np.testing.assert_allclose(marginal.sum(), 1.0, atol=1e-13)
    np.testing.assert_allclose(masses, initial.sum(axis=(0, 1)), atol=1e-13)
