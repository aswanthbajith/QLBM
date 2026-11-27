import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from qlbm.components.lqlga import LQLGAStreamingOperator
from qlbm.components.lqlga.streaming import logarithmic_depth_streaming_line_swaps
from qlbm.lattice import LQLGALattice
from milestone38 import gates
from milestone38.integer_check import block_reference
from milestone38.network import Tape
from milestone38.reference import C, pull, step as reference_step
from milestone38.solver import evolve, quantize
from milestone38.step import Physics, build
from milestone38.transport import layers, apply_layer
from milestone38.validation import fixture


@pytest.mark.parametrize("kind", ["product", "scale", "divide"])
def test_fixed_point_integer_oracles(kind):
    k, w = 3, 7
    s = 1 << k
    if kind == "scale":
        values = np.arange(-64, 64)[:, None]
        circuit = gates.scale_by(w, k, -3)
        expected = (values[:, 0] * (-3) + s // 2) // s
    elif kind == "product":
        values = np.array([(a, b) for a in range(-12, 13) for b in range(-12, 13)])
        circuit = gates.product(w, k)
        expected = (values.prod(axis=1) + s // 2) // s
    else:
        values = np.array([(a, b) for a in range(-32, 33) for b in range(5, 64)])
        circuit = gates.divide(w, k)
        a, b = values.T
        expected = np.sign(a) * ((abs(a) * s + b // 2) // b)
    np.testing.assert_array_equal(circuit.evaluate(values)[:, 0], expected)


def test_upstream_qiskit_line():
    lattice = LQLGALattice(
        {"lattice": {"dim": {"x": 4}, "velocities": "D1Q3"}, "geometry": []}
    )
    op = LQLGAStreamingOperator(lattice)
    assert op.logarithmic_depth_streaming_line_swaps(
        4, False
    ) == logarithmic_depth_streaming_line_swaps(4, False)
    plus, minus = lattice.get_velocity_qubits_of_line(0)
    left = lattice.velocity_index_flat(0, plus)
    right = lattice.velocity_index_flat(2, minus)
    start = np.zeros(1 << op.circuit.num_qubits, complex)
    start[1 << left] = 1 / np.sqrt(2)
    start[1 << right] = 1j / np.sqrt(2)
    after = Statevector(start).evolve(op.circuit)
    target = np.zeros_like(start)
    target[1 << lattice.velocity_index_flat(1, plus)] = 1 / np.sqrt(2)
    target[1 << lattice.velocity_index_flat(1, minus)] = 1j / np.sqrt(2)
    np.testing.assert_allclose(after.data, target, atol=1e-14)
    np.testing.assert_allclose(
        after.evolve(op.circuit.inverse()).data, start, atol=1e-14
    )


@pytest.mark.parametrize("shape", [(2, 2, 2), (4, 4, 4), (2, 4, 8)])
def test_all_streamed_words(shape):
    t = Tape(shape, 32)
    # Direction and cell form unique values, including rest and wall words.
    ticks = np.arange(26 * t.n, dtype=np.int64).reshape(26, *shape)
    z = t.bits(1)
    t.initialize(z, ticks)
    for layer in layers(shape):
        apply_layer(z, 0, t.n, t.pw, layer)
    expected = np.concatenate((pull(ticks[:19], C), pull(ticks[19:], C[:7])))
    np.testing.assert_array_equal(t.read(z, 0), expected)


def test_nonzero_target_reversal():
    t = build((2, 2, 2), Physics(gravity=0), 32)
    z = t.bits(1)
    t.initialize(z, quantize(fixture("moving", t.shape), t.k))
    # Nonzero second bank includes both signs and every site.
    rng = np.random.default_rng(380)
    z[t.bank : 2 * t.bank, 0] = rng.integers(0, 1 << t.n, t.bank, dtype=np.uint64)
    before = z.copy()
    t.advance(z, 0)
    t.advance(z, 0, inverse=True)
    np.testing.assert_array_equal(z, before)


def test_bounded_flux_path_with_independent_words():
    t = build((4, 4, 4), Physics(gravity=0), 40)
    p = quantize(fixture("limiter"), t.k)
    expected, active = block_reference(t, p)
    assert active
    z = t.bits(1)
    t.initialize(z, p)
    t.advance(z, 0)
    np.testing.assert_array_equal(t.read(z, 1), expected)
    assert not z[2 * t.bank :].any()


def test_evolve_both_fields():
    cfg = Physics(gravity=0)
    fields = fixture("moving", (2, 2, 2))
    ref = quantize(fields, 48) / (1 << 48)
    for _ in range(3):
        ref, _ = reference_step(ref, cfg)
    got = evolve(fields, 3, cfg)
    np.testing.assert_allclose(got, ref, atol=1e-10, rtol=0)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        build((3, 4, 4))
    with pytest.raises(ValueError):
        build(config=Physics(ratio=1e25))
    with pytest.raises(ValueError):
        quantize(np.full((26, 2, 2, 2), np.nan), 48)
    with pytest.raises(ValueError):
        quantize(np.full((26, 2, 2, 2), 0.25), 48)
    with pytest.raises(ValueError):
        Tape((2, 2, 2), 32).bits(0)


def test_qiskit_nonlinear_kernel_on_complex_input():
    from qiskit import QuantumCircuit
    from milestone38.qcfd import WordKernel

    primitive = WordKernel(gates.choose(2), False, "signed_select")
    circuit = QuantumCircuit(primitive.num_qubits)
    circuit.append(primitive, circuit.qubits)
    state = np.zeros(1 << circuit.num_qubits, complex)
    # flag, yes/no and dirty output, all in little-endian two-bit words
    cases = [(0, 1, 2, 3, 1 / np.sqrt(2)), (1, 3, 1, 1, 1j / np.sqrt(2))]
    expected = np.zeros_like(state)
    for flag, yes, no, out, weight in cases:
        base = flag | (yes << 1) | (no << 3)
        state[base | (out << 5)] = weight
        expected[base | ((out ^ (yes if flag else no)) << 5)] = weight
    after = Statevector(state).evolve(circuit)
    np.testing.assert_allclose(after.data, expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        after.evolve(circuit.inverse()).data, state, atol=1e-14, rtol=0
    )


def test_pebbled_public_api_and_schedule():
    from milestone38.evolution import bank_count, calls, schedule

    for steps in (1, 2, 3, 4, 5, 8, 11):
        plan = list(schedule(steps, "pebbled"))
        assert len(plan) == calls(steps)
        assert max(max(a, b) for a, b, _ in plan) < bank_count(steps, "pebbled")
        assert list(schedule(steps, "pebbled", True)) == [
            (a, b, not inv) for a, b, inv in reversed(plan)
        ]
    cfg = Physics(gravity=0)
    x = fixture("moving", (2, 2, 2))
    np.testing.assert_array_equal(
        evolve(x, 3, cfg, 32, storage="history"),
        evolve(x, 3, cfg, 32, storage="pebbled"),
    )
    with pytest.raises(ValueError):
        evolve(x, 3, cfg, 32, storage="unknown")


def test_interrupted_replay_restores_all_outputs(tmp_path):
    from milestone38.dam_break import benchmark

    def stop(step, errors, seconds):
        if step == 2:
            raise InterruptedError("simulated interruption after committed checkpoint")

    with pytest.raises(InterruptedError):
        benchmark(
            (2, 2, 2), 3, 48, progress=stop, checkpoint_dir=tmp_path, checkpoint_every=2
        )
    expected = benchmark((2, 2, 2), 3, 48, tmp_path / "control.npz")
    got = benchmark(
        (2, 2, 2),
        3,
        48,
        tmp_path / "restored.npz",
        checkpoint_dir=tmp_path,
        resume=True,
    )
    for name in (
        "max_f_error",
        "max_h_error",
        "max_phase_rmse",
        "initial_geometry",
        "final_geometry",
        "resources",
        "phase_mass_tick_drift",
        "numerical_pass",
    ):
        assert got[name] == expected[name]
    with (
        np.load(tmp_path / "control.npz") as a,
        np.load(tmp_path / "restored.npz") as b,
    ):
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    with pytest.raises(ValueError, match="configuration"):
        benchmark((2, 2, 2), 4, 48, checkpoint_dir=tmp_path, resume=True)
    with (tmp_path / "history.u64").open("r+b") as f:
        first = f.read(1)
        f.seek(0)
        f.write(bytes([first[0] ^ 1]))
    with pytest.raises(ValueError, match="digest"):
        benchmark((2, 2, 2), 3, 48, checkpoint_dir=tmp_path, resume=True)


def test_archive_checker_rejects_truncated_or_duplicate_timesteps(tmp_path):
    from milestone38.compare_archive import compare, schedule

    for bad in ([0, 64, 64], [0, 64]):
        with pytest.raises(ValueError):
            schedule(bad, [0, 64, 128], "candidate")
    (tmp_path / "report.json").write_text('{"status":"running","completed_steps":896}')
    with pytest.raises(ValueError, match="completed"):
        compare(tmp_path, tmp_path, "reference")


def test_public_types_and_bank_bounds():
    assert Tape(np.array([4, 4, 4], dtype=np.int64), np.int32(48)).n == 64
    with pytest.raises(ValueError):
        quantize(np.zeros((26, 2, 2, 2)), 48.0)
    ticks = quantize(np.zeros((26, 2, 2, 2), np.int8), 48)
    assert ticks.dtype == np.int64
    with pytest.raises(ValueError):
        quantize(ticks.astype(complex), 48)
    t = Tape((2, 2, 2), 32)
    registers = t.bits(2)
    for i in (-1, 3):
        with pytest.raises(ValueError):
            t.read(registers, i)
    with pytest.raises(ValueError):
        t.apply_pair(registers, 0, 0)


def test_stale_summary_is_rejected():
    from milestone38.compare_archive import verify_history

    columns = ["f_error", "h_error", "alpha_rmse", "speed", "min_phase", "max_phase"]
    rows = np.array(
        [[0.0, 0.0, 0.0, 0.01, 0.1, 0.9], [1e-12, 2e-12, 3e-13, 0.02, 0.0, 1.0]]
    )
    report = dict(
        max_f_error=1e-12,
        max_h_error=2e-12,
        max_phase_rmse=3e-13,
        max_speed=0.02,
        phase_range=[0.0, 1.0],
        worst_phase_bound=0.0,
        phase_mass_tick_drift=0,
        wet_cell_disagreements=0,
        geometry_mismatches=0,
    )
    verify_history(report, rows, columns)
    rows[0, 0] = 1e-9
    with pytest.raises(ValueError, match="history/report"):
        verify_history(report, rows, columns)
