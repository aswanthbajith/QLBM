import numpy as np
import pytest
from qiskit import QuantumCircuit
from qlbm.multiphase import (
    CheckpointPlan,
    PhaseRegionMass,
    Physics,
    PopulationEvolution,
    build,
    evolve,
    quantize,
)
from qlbm.multiphase.lattice import C19
from qlbm.multiphase.network import Tape, unpack
from qlbm.multiphase.shared_faces import pressure_faces
from milestone38.integer_check import block_reference
from milestone38.reference import step
from milestone38.validation import fixture
from coherent_evolution.verify import structural_tests
from coherent_evolution.reduced import EXPONENTS, product_row


def test_small_optima_and_signed_ties():
    records = structural_tests()
    assert all(row[2] == row[3] for row in records["bfs"])
    assert records["halfway_products"] == 832


@pytest.mark.parametrize(
    "steps,banks", [(0, None), (4, 3), (4, 6), (True, None), (3, True)]
)
def test_invalid_plan(steps, banks):
    with pytest.raises(ValueError):
        CheckpointPlan(steps, banks)


def test_shared_signed_faces_edges_corners_and_halfway_rounding():
    t = Tape((4, 2, 4), 32)
    z, y, x = t.positions.T
    density = np.where((x + y + z) % 2, 3, 1)
    pressure = x - 2 * y + 3 * z - 3
    rho = t.constant(density.reshape(t.shape))
    p = t.constant(pressure.reshape(t.shape))
    contrasts, weighted = pressure_faces(t, C19[1:], rho, p)
    regs = t.bits(1)
    layout = t.pair_layout(2, 0, 1)
    for op in t.ops:
        op.apply(regs, layout, False, t.last_mask)
    ties = collapsed = partial = 0
    for direction, q, w in zip(C19[1:], contrasts, weighted, strict=True):
        dst = np.clip(t.positions + direction[::-1], 0, np.array(t.shape) - 1)
        other = np.ravel_multi_index(dst.T, t.shape)
        d = density[other] - density
        denom = density[other] + density
        quotient = np.sign(d) * ((abs(d) * t.S + denom // 2) // denom)
        raw = quotient * (pressure + pressure[other])
        np.testing.assert_array_equal(unpack(regs[list(q)], t.n), quotient)
        np.testing.assert_array_equal(
            unpack(regs[list(w)], t.n), (raw + t.S // 2) // t.S
        )
        ties += np.count_nonzero(raw % t.S == t.S // 2)
        face_count = np.count_nonzero(dst - t.positions, axis=1)
        partial += np.count_nonzero(
            (face_count > 0) & (face_count < np.count_nonzero(direction))
        )
        collapsed += np.count_nonzero(face_count == 0)
    assert min(ties, partial, collapsed) > 0
    for op in reversed(t.ops):
        op.apply(regs, layout, True, t.last_mask)
    assert not regs.any()


@pytest.mark.parametrize("storage", ["history", "pebbled", "budgeted"])
def test_public_regional_and_complete_output(storage):
    cfg = Physics(gravity=0)
    values = fixture("random", (2, 2, 2))
    t = build(values.shape[1:], cfg, 32, share_faces=False)
    obs = PhaseRegionMass(t.shape, 32, [0, 3, 7])
    ticks = quantize(values, t.k)
    f = ticks / t.S
    for _ in range(3):
        ticks, _ = block_reference(t, ticks)
        f, _ = step(f, cfg)
    kw = dict(storage=storage, share_faces=True)
    desired = int(ticks[19:].reshape(7, -1)[:, obs.sites].sum())
    assert evolve(values, 3, cfg, 32, region_sites=obs.sites, **kw) == desired
    np.testing.assert_array_equal(evolve(values, 3, cfg, 32, **kw) * t.S, ticks)
    np.testing.assert_allclose(ticks / t.S, f, rtol=0, atol=1e-8)


def test_native_top_level_wires_and_adjoint():
    t = build((2, 2, 2), Physics(gravity=0), 32, share_faces=True)
    reg = PhaseRegionMass(t.shape, t.k, [0])
    q = PopulationEvolution(t, 2, region=reg)
    assert q.plan.calls == 3 and len(q.circuit.data) == 2 * 3 + 7
    # Check every native source, destination and workspace mapping independently.
    size = (t.cursor + t.scratch + t.bank) * t.n
    bank = t.bank * t.n
    assert q.circuit.num_qubits == size + reg.extra
    native = q.circuit.data
    paired = list(q.plan.moves()) + list(q.plan.moves(True))
    for ix, (a, b, rev) in zip([0, 1, 2, 10, 11, 12], paired, strict=True):
        ci = native[ix]
        qq = ci.qubits
        assert ci.operation.backward == rev
        for off, actual in ((0, a * bank), (bank, b * bank), (2 * bank, 3 * bank)):
            assert q.circuit.find_bit(qq[off]).index == actual
    assert native[0].operation.definition.size() > 1000
    assert native[0].operation.inverse().inverse() is native[0].operation
    with pytest.raises(ValueError):
        reg.append_qiskit(QuantumCircuit(2), 0, 1)


def test_signed_modular_accumulation_undoes_dirty_target():
    t = build((2, 2, 2), Physics(), 32)
    z = t.bits(1)
    v = quantize(fixture("random", t.shape), t.k)
    t.initialize(z, v)
    reg = PhaseRegionMass(t.shape, t.k, [1, 2, 6, 7])
    ext = np.zeros(reg.extra, np.uint8)
    ext[: reg.width] = 1
    before = z.copy()
    reg.apply(z[: t.bank], ext)
    total = int(v[19:].reshape(7, -1)[:, reg.sites].sum())
    assert sum(int(x) << j for j, x in enumerate(ext[: reg.width])) == (total - 1) % (
        1 << reg.width
    )
    assert not ext[reg.width :].any()
    reg.apply(z[: t.bank], ext, True)
    assert ext[: reg.width].all() and not ext[reg.width :].any()
    np.testing.assert_array_equal(z, before)
    for bad in ([], [0, 0], [-1], [8], [0.1]):
        with pytest.raises(ValueError):
            PhaseRegionMass(t.shape, t.k, bad)


def test_degree_two_products_keep_cross_sector():
    x = np.eye(6)[1]
    y = np.eye(6)[2]
    np.testing.assert_array_equal(product_row(x, y), np.eye(6)[EXPONENTS.index((1, 1))])
    np.testing.assert_array_equal(product_row(product_row(x, x), y), np.zeros(6))


def test_archived_material_law_rejects_wrong_ratio():
    from milestone38.compare_archive import check_material_fields

    c = {"nu_liquid": 0.002, "ratio": 830.0, "mu_ratio": 55.0}
    a = np.array([0.0, 0.3, 0.8, 1.0])
    data = {
        "alpha": a,
        "rho": a + (1 - a) / c["ratio"],
        "mu": c["nu_liquid"] * (a + (1 - a) / c["mu_ratio"]),
    }
    check_material_fields(data, c, "reference")
    with pytest.raises(ValueError, match="material law"):
        check_material_fields(data, {**c, "ratio": 810.0}, "reference")
    with pytest.raises(ValueError, match="material law"):
        check_material_fields(data, {**c, "mu_ratio": 45.0}, "gate")


def test_failed_resume_preserves_committed_progress_and_allows_retry(tmp_path):
    import json
    from types import SimpleNamespace
    from milestone38.dam_break import benchmark, run

    initial = {"status": "running", "completed_steps": 2, "requested_steps": 4}
    (tmp_path / "report.json").write_text(json.dumps(initial))

    def interrupt(i, _, __):
        if i == 2:
            raise RuntimeError("interruption after checkpoint")

    with pytest.raises(RuntimeError):
        benchmark(
            (2, 2, 2),
            4,
            32,
            progress=interrupt,
            checkpoint_dir=tmp_path,
            checkpoint_every=2,
            share_faces=True,
        )
    before = (tmp_path / "checkpoint.npz").read_bytes()
    args = SimpleNamespace(
        shape=(2, 2, 2),
        steps=4,
        bits=32,
        output=tmp_path,
        resume=True,
        checkpoint_every=2,
        share_faces=False,
    )
    with pytest.raises(ValueError, match="checkpoint configuration"):
        run(args)
    record = json.loads((tmp_path / "report.json").read_text())
    assert record["status"] == "failed" and record["completed_steps"] == 2
    assert (tmp_path / "checkpoint.npz").read_bytes() == before
    args.share_faces = True
    run(args)
    record = json.loads((tmp_path / "report.json").read_text())
    assert record["status"] == "completed" and record["completed_steps"] == 4
    assert record["run_parameters"]["share_faces"]


def test_recycled_allocator_ranged_guards_and_dirty_targets():
    from qlbm.multiphase.workspace import recycle_routes

    t = build(
        (2, 4, 2), Physics(gravity=0), 32, share_faces=True, recycle_workspace=True
    )
    old = build(t.shape, Physics(gravity=0), 32)
    ticks = quantize(fixture("limiter", t.shape), 32)
    state = ticks
    decisions = []
    for _ in range(2):
        a, flag = block_reference(t, state)
        b, previous = block_reference(old, state)
        assert flag == previous
        np.testing.assert_array_equal(a, b)
        decisions.append(flag)
        state = a
    # The perturbation hits the short x wall on the first stream.
    assert decisions == [False, True]
    allocation = t.allocation
    assert allocation["saved_logical_wires"] > 0
    assert (
        allocation["candidate_planes"] - allocation["pool_peak"]
        == allocation["saved_logical_wires"] // t.n
    )
    with pytest.raises(ValueError):
        recycle_routes(t)
    with pytest.raises(ValueError):
        t.allocate(1)
    z = t.bits(1)
    t.initialize(z, ticks)
    random = np.random.default_rng(45)
    z[t.bank : 2 * t.bank] = random.integers(
        0, 1 << t.n, size=z[t.bank : 2 * t.bank].shape, dtype=np.uint64
    )
    prior = z.copy()
    t.advance(z, 0)
    t.advance(z, 0, inverse=True)
    np.testing.assert_array_equal(z, prior)


def test_recycled_and_original_regional_api_agree():
    values = fixture("random", (2, 2, 2))
    opt = dict(
        steps=3,
        config=Physics(gravity=0),
        k=32,
        storage="budgeted",
        region_sites=[0, 2, 6],
    )
    assert evolve(values, **opt) == evolve(
        values, **opt, share_faces=True, recycle_workspace=True
    )


def test_last_step_signed_phase_flux_and_native_wiring():
    from qlbm.multiphase import PhasePlaneFlux

    cfg = Physics(gravity=0)
    shape = (2, 4, 4)
    v = fixture("limiter", shape)
    t = build(shape, cfg, 32)
    older = quantize(v, 32)
    for n in (1, 2):
        newer, flag = block_reference(t, older)
        assert flag
        cut = 1
        expected = int(
            (newer[19:, :, :, cut + 1 :] - older[19:, :, :, cut + 1 :]).sum()
        )
        obtained = evolve(
            v,
            n,
            cfg,
            32,
            storage="budgeted",
            flux_plane=("x", cut),
            share_faces=True,
            recycle_workspace=True,
        )
        assert expected == obtained
        older = newer
    flux = PhasePlaneFlux(shape, 32, "x", cut)
    direct = QuantumCircuit(26 * t.n * t.pw + flux.extra)
    flux.append_qiskit(direct, 0, 26 * t.n * t.pw)
    expected_sources = [(cell, 1, False) for cell in range(t.n) if cell % 4 == cut + 1]
    expected_sources += [(cell, 2, True) for cell in range(t.n) if cell % 4 == cut]
    for op, (cell, direction, undo) in zip(direct.data, expected_sources, strict=True):
        assert op.operation.backward == undo
        assert (
            direct.find_bit(op.qubits[0]).index == (19 + direction) * t.pw * t.n + cell
        )
    narrow = PhasePlaneFlux((2, 2, 2), 32, "y", 0)
    assert (
        PopulationEvolution(build((2, 2, 2), cfg, 32), 1, region=narrow).circuit.size()
        == 10
    )
    for plane in (("x", 3), ("energy", 0), ("x", True)):
        with pytest.raises(ValueError):
            PhasePlaneFlux(shape, 32, *plane)


def test_long_checkpoint_restarts_and_rejects_corrupt_registers(tmp_path):
    from coherent_evolution.long_run import run

    first = run(2, 3, tmp_path, recycle_workspace=True)
    second = run(2, 3, tmp_path, recycle_workspace=True)
    assert first["endpoint_sha256"] == second["endpoint_sha256"]
    assert second["adjoint_restored_all_bits"]
    with pytest.raises(ValueError, match="different reference run"):
        run(3, 4, tmp_path, recycle_workspace=True)
    file = tmp_path / "registers.npz"
    with np.load(file, allow_pickle=False) as data:
        damaged = dict(data)
    damaged["registers"][0, 0] ^= np.uint64(1)
    np.savez(file, **damaged)
    with pytest.raises(ValueError, match="integrity"):
        run(2, 3, tmp_path, recycle_workspace=True)
