"""Regression guards for the connected mass-current correction and compact compiler."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from milestone38.dam_break import benchmark, run
from milestone38.integer_check import block_reference
from milestone38.reference import C, step
from milestone38.validation import fixture
from phase_flux_momentum.acceptance import verify
from phase_flux_momentum.interventions import pair
from phase_flux_momentum.reference import advance, moment

from qlbm.multiphase import Physics, build, evolve, quantize
from qlbm.multiphase.gates import rounded_shift
from qlbm.multiphase.kernels.polynomial import InterfacePolynomial
from qlbm.multiphase.network import Route, Tape
from qlbm.multiphase.phase_momentum import _lift


def test_manufactured_perturbation():
    old, new = (pair(name, 998 / 1.2, True) for name in ("baseline", "donor"))
    assert new["phase_cells_changed"] == old["phase_cells_changed"] == 2
    assert new["phase_sum_difference_ticks"] == 0
    assert abs(new["physical_momentum_difference"]) < 1e-11


@pytest.mark.parametrize("fixture_name", ["moving", "random", "limiter"])
@pytest.mark.parametrize("scheme", ["centered", "donor"])
def test_exact_compact_equivalence(fixture_name, scheme):
    shape = (2, 4, 4)
    cfg = Physics(gravity=0)
    values = fixture(fixture_name, shape)
    generic = build(shape, cfg, 48, phase_momentum=scheme)
    compact = build(
        shape,
        cfg,
        48,
        phase_momentum=scheme,
        share_faces=True,
        recycle_workspace=True,
        compact_arithmetic=True,
    )
    ticks = quantize(values, 48)
    state = compact.bits(2)
    compact.initialize(state, ticks)
    initial = state.copy()
    float_ref = ticks / (1 << 48)
    for n in range(2):
        ticks, flag = block_reference(generic, ticks)
        if n == 0:
            assert flag == (fixture_name == "limiter")
        compact.advance(state, n)
        actual = compact.read(state, n + 1)
        np.testing.assert_array_equal(actual, ticks)
        float_ref, _ = advance(float_ref, cfg, scheme=scheme)
        np.testing.assert_allclose(actual / compact.S, float_ref, rtol=0, atol=2e-11)
    assert not state[3 * compact.bank :].any()
    for n in (1, 0):
        compact.advance(state, n, inverse=True)
    np.testing.assert_array_equal(state, initial)


def test_dirty_target_and_hermite_moments():
    shape = (8, 8, 8)
    rng = np.random.default_rng(470)
    ticks = rng.integers(-97, 98, (3, *shape))
    t = Tape(shape, 48, compact_arithmetic=True)
    projected = _lift(t, t.inputs[:3])
    # Read the lift itself before the final streaming layer.
    for field, dst in zip(projected, t.outputs):
        t.post.append(Route(np.array(t.fit(field, t.pw)), np.array(dst)))
    z = t.bits(1)
    fields = np.zeros((26, *shape), np.int64)
    fields[:3] = ticks
    t.initialize(z, fields)
    layout = t.pair_layout(2, 0, 1)
    for block in t.ops:
        block.apply(z, layout, False, t.last_mask)
    for copy in t.post:
        copy.apply(z, layout, False, t.last_mask)
    out = t.read(z, 1)[:19]
    np.testing.assert_array_equal(out.sum(axis=0), np.zeros(shape))
    np.testing.assert_array_equal(moment(out), ticks)
    second = np.einsum("ia,ib,i...->ab...", C, C, out)
    assert np.abs(second).max() <= 1
    for d in range(3):
        for e in range(d):
            assert not np.any(second[d, e])
    t = build((2, 2, 2), Physics(), 32, phase_momentum="donor", compact_arithmetic=True)
    z = t.bits(1)
    t.initialize(z, quantize(fixture("random", t.shape), 32))
    z[t.bank : 2 * t.bank, 0] = rng.integers(0, 256, t.bank, dtype=np.uint64)
    before = z.copy()
    t.advance(z, 0)
    t.advance(z, 0, inverse=True)
    np.testing.assert_array_equal(z, before)


def test_zero_density_contrast_and_default():
    cfg = Physics(ratio=1, gravity=0)
    old = build((2, 2, 2), cfg, 40)
    donor = build(old.shape, cfg, 40, phase_momentum="donor")
    assert old.resources() == donor.resources()
    values = fixture("moving", old.shape)
    np.testing.assert_array_equal(
        evolve(values, 2, cfg, 40), evolve(values, 2, cfg, 40, phase_momentum="donor")
    )
    for name in ("baseline", "centered", "donor"):
        ref, _ = advance(values, cfg, scheme=name)
        np.testing.assert_array_equal(ref, step(values, cfg)[0])
    with pytest.raises(ValueError, match="phase momentum"):
        build(old.shape, cfg, 40, phase_momentum="invalid")


def test_frozen_primary_physics_omits_inactive_capillary_circuit():
    from qlbm.multiphase.step import kernels

    cfg = Physics.primary_validation()
    assert (cfg.ratio, cfg.mu_ratio, cfg.sigma) == (4.0, 1.0, 0.0)
    blocks = kernels(32, cfg)
    assert blocks[1] is None and blocks[3] is None
    viscosity_bounds = blocks[0].materials.coefficients[1]
    assert viscosity_bounds[0] == viscosity_bounds[1]

    t = build(
        (2, 2, 2),
        cfg,
        32,
        share_faces=True,
        phase_momentum="donor",
        pressure_transport="balanced",
        compact_arithmetic=True,
    )
    assert "phase stencil and capillary force" not in t.stages
    assert all(word == t.capillary_acceleration[0] for word in t.capillary_acceleration)

    values = np.zeros((26, 2, 2, 2))
    alpha = np.array(
        [[[0.9, 0.9], [0.9, 0.9]], [[0.9, 0.3], [0.3, 0.3]]], dtype=float
    )
    values[0] = cfg.ratio**-1 + alpha * (1 - cfg.ratio**-1)
    values[19] = alpha
    ticks = quantize(values, 32)
    expected, _ = block_reference(t, ticks)
    expected, _ = block_reference(t, expected)
    registers = t.bits(2)
    t.initialize(registers, ticks)
    t.advance(registers, 0)
    t.advance(registers, 1)
    actual = t.read(registers, 2)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(t.read(registers, 0), ticks)
    assert int(actual[19:].sum(dtype=object)) == int(ticks[19:].sum(dtype=object))
    phase = actual[19:].sum(axis=0)
    assert np.all((phase >= 0) & (phase <= t.S))


def test_reduced_scope_finite_width_dam_break_four_connected_steps():
    from phase_flux_momentum.reduced_scope import run

    history = run((4, 4, 8), 4, 32, storage="history")
    pebbled = run((4, 4, 8), 4, 32, storage="pebbled")
    assert history["status"] == pebbled["status"] == "passed"
    assert history["endpoint_sha256"] == pebbled["endpoint_sha256"]
    for record in (history, pebbled):
        assert record["intermediate_population_readouts"] == 0
        assert record["endpoint_integer_disagreements"] == 0
        assert record["adjoint_restored_initial_registers"]
        assert record["phase_mass_drift_ticks"] == 0
        assert record["max_population_error_vs_float_reference"] < 1e-8


def test_dependency_aware_route_recycling_preserves_superposition():
    from types import SimpleNamespace

    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    operations = [
        Route(np.array([0]), np.array([2])),
        Route(np.array([2]), np.array([3])),
        Route(np.array([3]), np.array([4])),
        Route(np.array([4]), np.array([5])),
        Route(np.array([0]), np.array([6])),
    ]
    tape = SimpleNamespace(
        cursor=7,
        scratch=0,
        n=1,
        bank=1,
        ops=operations,
        stages=["route"] * len(operations),
        narrow_checks={},
        post=[Route(np.array([5]), np.array([1]))],
        capillary_acceleration=(),
        viscous_acceleration=(),
        limiter_flag=(0,),
        consts={},
        neighbours={},
        fitted={},
    )
    from qlbm.multiphase.workspace import recycle_routes

    tape = recycle_routes(tape)
    assert tape.allocation["released_loads"] == 4
    assert tape.allocation["saved_logical_wires"] == 1

    circuit = QuantumCircuit(tape.cursor)
    circuit.h(0)
    for op in tape.ops:
        for src, dst in zip(op.src, op.dst, strict=True):
            circuit.cx(int(src), int(dst))
    for op in tape.post:
        for src, dst in zip(op.src, op.dst, strict=True):
            circuit.cx(int(src), int(dst))
    for op in reversed(tape.ops):
        for src, dst in zip(op.src, op.dst, strict=True):
            circuit.cx(int(src), int(dst))

    expected = np.zeros(1 << tape.cursor, complex)
    expected[[0, 3]] = 2**-0.5
    np.testing.assert_allclose(
        Statevector.from_instruction(circuit).data, expected, rtol=0, atol=1e-12
    )


def test_public_readout_continuity():
    shape = (2, 4, 4)
    cfg = Physics(gravity=0)
    fields = fixture("random", shape)
    kw = dict(
        config=cfg,
        k=48,
        phase_momentum="donor",
        compact_arithmetic=True,
        storage="budgeted",
        share_faces=True,
        recycle_workspace=True,
    )
    sites = np.flatnonzero(np.indices(shape)[2].ravel() >= 2)
    mass = [evolve(fields, n, region_sites=sites, **kw) for n in (2, 3)]
    flux = evolve(fields, 3, flux_plane=("x", 1), **kw)
    assert mass[1] - mass[0] == flux
    out = evolve(fields, 3, **kw)
    assert (
        int(
            np.rint(out[19:] * (1 << 48))
            .astype(np.int64)
            .reshape(7, -1)[:, sites]
            .sum()
        )
        == mass[-1]
    )


def test_shifts_and_thin_interface_polynomial():
    checked = 0
    for w in range(3, 10):
        a = np.arange(-(1 << (w - 1)), 1 << (w - 1))
        for s in range(1, w):
            np.testing.assert_array_equal(
                rounded_shift(w, w - 1, s).evaluate(a[:, None])[:, 0],
                (a + (1 << (s - 1))) // (1 << s),
            )
            checked += len(a)
    assert checked == 7168
    k = 48
    S = 1 << k
    c = InterfacePolynomial(k, 1.0, compact=None, lap_den=6)
    values = np.array(
        [
            [a, l]
            for a in (-1, 0, S // 8, S // 2, 7 * S // 8, S, S + 1)
            for l in (-30 * S, 0, 30 * S)
        ],
        dtype=np.int64,
    )
    assert c.compact
    np.testing.assert_array_equal(c.evaluate(values), c.reference(values))


def test_checkpoint_modes_and_stale_validation(tmp_path):
    params = dict(
        shape=(2, 2, 4),
        steps=3,
        k=48,
        share_faces=True,
        recycle_workspace=True,
        phase_momentum="donor",
    )

    def stop(n, *_):
        if n == 2:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        benchmark(**params, checkpoint_dir=tmp_path, checkpoint_every=1, progress=stop)
    for change in (dict(phase_momentum="centered"), dict(compact_arithmetic=True)):
        with pytest.raises(ValueError, match="configuration"):
            benchmark(**(params | change), checkpoint_dir=tmp_path, resume=True)
    out = benchmark(
        **params, checkpoint_dir=tmp_path, resume=True, archive=tmp_path / "resumed.npz"
    )
    assert out["numerical_pass"]
    destination = tmp_path / "complete"
    destination.mkdir()
    run(
        SimpleNamespace(
            output=destination,
            shape=params["shape"],
            steps=3,
            bits=48,
            share_faces=True,
            recycle_workspace=True,
            resume=False,
            checkpoint_every=1,
            phase_momentum="donor",
        )
    )
    good = verify(destination, expected_shape=params["shape"], expected_steps=3)
    assert good["status"] == "passed"
    with (
        np.load(tmp_path / "resumed.npz") as a,
        np.load(destination / "fields.npz") as b,
    ):
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    with np.load(destination / "fields.npz") as b:
        changed = {key: b[key] for key in b.files}
    changed["velocity"][0, 0, 0, 0, 0] += 0.0001
    np.savez(destination / "fields.npz", **changed)
    with pytest.raises(ValueError, match="saved macro"):
        verify(destination, expected_shape=params["shape"], expected_steps=3)
    report = destination / "report.json"
    data = json.loads(report.read_text())
    data["status"] = "failed"
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="did not complete"):
        verify(destination, expected_shape=params["shape"], expected_steps=3)


def test_signed_partial_products_on_halfway_and_overflow():
    from itertools import product

    from phase_flux_momentum.product_study import measure

    for width in (2, 4, 6):
        v = np.array(
            list(product(range(-(1 << (width - 1)), 1 << (width - 1)), repeat=2))
        )
        for k in (1, width - 1):
            assert measure(width, k, v)["ties"] > 0


def test_density_weighting_closes_raw_budget_but_disturbs_uniform_pressure():
    from phase_flux_momentum.pressure_gauge import pressure_case

    base = pressure_case(32, 998 / 1.2, "donor", 1e-5, 2)
    weighted = pressure_case(32, 998 / 1.2, "density_weighted", 1e-5, 2)
    equal = pressure_case(32, 1.0, "density_weighted", 1e-5, 2)
    assert max(abs(x) for x in weighted["first_raw_budget_residual"]) < 1e-14
    assert weighted["records"][0]["max_speed"] > 5 * base["records"][0]["max_speed"]
    assert equal["records"][-1]["max_speed"] < 1e-14


def test_long_resume_uses_observed_output_and_binds_step(tmp_path):
    from coherent_evolution.long_run import run, save_state

    first = run(2, 3, tmp_path, recycle_workspace=True, phase_momentum="donor")
    second = run(2, 3, tmp_path, recycle_workspace=True, phase_momentum="donor")
    assert first["endpoint_source"] == "observed gate bank"
    assert second["endpoint_source"] == "persisted gate observation"
    file = tmp_path / "registers.npz"
    with np.load(file, allow_pickle=False) as f:
        data = dict(f)
    unchanged = {k: v.copy() for k, v in data.items()}
    data["moves"] = data["moves"] - 1
    np.savez(file, **data)
    with pytest.raises(ValueError, match="integrity"):
        run(2, 3, tmp_path, recycle_workspace=True, phase_momentum="donor")
    for k in ("endpoint", "payload_sha256"):
        unchanged.pop(k)
    np.savez(file, **unchanged)
    recovered = run(2, 3, tmp_path, recycle_workspace=True, phase_momentum="donor")
    assert recovered["endpoint_sha256"] == first["endpoint_sha256"]
    assert recovered["legacy_recovery_oracle_calls"] > 0
    ref_file = tmp_path / "reference.npz"
    with np.load(ref_file, allow_pickle=False) as f:
        ref = dict(f)
    key = str(ref.pop("signature"))
    ref.pop("payload_sha256")
    ref["max_error"][:] = 0.1
    save_state(ref_file, key, **ref)
    with pytest.raises(ArithmeticError, match="tolerance"):
        run(2, 3, tmp_path, recycle_workspace=True, phase_momentum="donor")


def test_packed_orbit_detects_interior_corruption(tmp_path):
    from phase_flux_momentum.orbit_check import compare

    runs = [tmp_path / "reference", tmp_path / "compact"]
    for directory, compact in zip(runs, (False, True), strict=True):
        directory.mkdir()
        run(
            SimpleNamespace(
                shape=(2, 2, 4),
                steps=3,
                bits=48,
                share_faces=True,
                recycle_workspace=True,
                phase_momentum="donor",
                compact_arithmetic=compact,
                output=directory,
                checkpoint_every=1,
                keep_history=True,
                resume=False,
            )
        )
    result = compare(*runs)
    assert result["packed_banks_compared"] == 4
    assert result["evolved_population_words"] == 3 * 16 * 26
    with (runs[1] / "history.u64").open("r+b") as journal:
        journal.seek(result["bytes_per_journal"] // 4)
        value = journal.read(1)[0]
        journal.seek(-1, 1)
        journal.write(bytes([value ^ 1]))
    with pytest.raises(ValueError, match="at step 1"):
        compare(*runs)

    # Independent conservation detects a shared bad bit in two otherwise matching journals.
    for directory in runs:
        with (directory / "history.u64").open("r+b") as stream:
            bank_bytes = result["bytes_per_journal"] // 4
            stream.seek(bank_bytes)
            stream.write(bytes([value]))
            stream.seek(bank_bytes + 19 * 51 * 8)
            raw = stream.read(1)[0]
            stream.seek(-1, 1)
            stream.write(bytes([raw ^ 1]))
    with pytest.raises(ValueError, match="phase mass"):
        compare(*runs)


def test_readout_checkpoints_and_budget():
    from phase_flux_momentum.visiting import schedule_checks
    from qlbm.multiphase.checkpoints import plan, readout_plan

    rows = schedule_checks()
    assert all(r["visited_calls"] == r["bfs_optimum"] for r in rows)
    assert readout_plan(32, 7).calls == 80
    assert plan(32, 7).calls == 193
    assert readout_plan(3, 3).calls == 4
    with pytest.raises(ValueError, match="bank count"):
        plan(3, 3)
    for n, b in [(0, None), (False, None), (1, 1), (3, 2), (3, 5)]:
        with pytest.raises(ValueError):
            readout_plan(n, b)


def test_observable_only_minimum_budget_and_control():
    from qlbm.multiphase import PhasePlaneFlux
    from qlbm.multiphase.evolution import readout_resources

    cfg = Physics(gravity=0)
    initial = fixture("moving", (2, 2, 2))
    kw = dict(
        config=cfg,
        k=32,
        share_faces=True,
        recycle_workspace=True,
        phase_momentum="donor",
        compact_arithmetic=True,
    )
    full = evolve(initial, 3, storage="history", **kw)
    ticks = np.rint(full * (1 << 32)).astype(np.int64)
    expected = int(ticks[20, :, :, 1].sum() - ticks[21, :, :, 0].sum())
    assert (
        evolve(initial, 3, storage="budgeted", banks=3, flux_plane=("x", 0), **kw)
        == expected
    )
    with pytest.raises(ValueError, match="bank count"):
        evolve(initial, 3, storage="budgeted", banks=3, **kw)
    t = build((2, 2, 2), cfg, 32, phase_momentum="donor", compact_arithmetic=True)
    flux = PhasePlaneFlux(t.shape, 32, "x", 0)
    cost = readout_resources(t, 3, flux, banks=3)
    each = t.resources(1)
    assert (
        cost["gates"]["Toffoli"]
        == 8 * each["per_step"]["Toffoli"] + flux.resources()["Toffoli"]
    )
    assert (
        cost["logical_qubits"]
        == 3 * each["one_bank_qubits"] + each["work_qubits"] + flux.extra
    )
