"""Verify observable-specific reversible checkpointing with an independent fluid reference."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from milestone38.dam_break import initial_conditions, write_status
from milestone38.integer_check import block_reference
from milestone38.validation import fixture

from qlbm.multiphase import PhasePlaneFlux, PhaseRegionMass, Physics, build, quantize
from qlbm.multiphase.checkpoints import plan, readout_plan
from qlbm.multiphase.evolution import readout_resources

from .reference import advance


def shortest(n, b):
    """Shortest legal schedule to reach the final time with at most b occupied banks."""
    queue = deque([(1, 0)])
    visited = {1}
    while queue:
        mask, depth = queue.popleft()
        if mask & (1 << n):
            return depth
        for t in range(1, n + 1):
            nxt = mask ^ (1 << t)
            if mask & (1 << (t - 1)) and nxt.bit_count() <= b and nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, depth + 1))
    return None


def schedule_checks():
    counts = []
    for n in range(1, 16):
        for b in range(2, min(n + 1, 6) + 1):
            minimum = shortest(n, b)
            if minimum is None:
                try:
                    readout_plan(n, b)
                except ValueError:
                    continue
                raise AssertionError("impossible bank budget accepted")
            p = readout_plan(n, b)
            moves = list(p.moves())
            live = [0] + [None] * (b - 1)
            for direction in (False, True):
                if direction:
                    assert live[1] == n
                    assert list(p.moves(True)) == [
                        (a, c, not rev) for a, c, rev in reversed(moves)
                    ]
                for a, c, rev in p.moves(direction):
                    assert live[a] is not None and a != c and c != 0
                    target = live[a] + 1
                    if rev:
                        assert live[c] == target
                        live[c] = None
                    else:
                        assert live[c] is None
                        live[c] = target
            assert (
                live == [0] + [None] * (b - 1)
                and len(moves) == p.calls
                and p.calls >= minimum
            )
            counts.append(
                dict(steps=n, banks=b, visited_calls=p.calls, bfs_optimum=minimum)
            )
    return counts


def measure(n, b):
    shape = (2, 2, 2)
    cfg = Physics(gravity=0)
    t = build(
        shape,
        cfg,
        48,
        share_faces=True,
        recycle_workspace=True,
        phase_momentum="donor",
        compact_arithmetic=True,
    )
    orig = build(shape, cfg, 48, phase_momentum="donor")
    start = quantize(fixture("moving", shape), t.k)
    exact = start.copy()
    floating = start / t.S
    worst = 0.0
    for _ in range(n):
        exact, _ = block_reference(orig, exact)
        floating, _ = advance(floating, cfg, scheme="donor")
        worst = max(worst, float(abs(exact / t.S - floating).max()))
    if worst >= 1e-8:
        raise AssertionError("floating reference tolerance")
    p = readout_plan(n, b)
    w = t.bits(p.banks - 1)
    t.initialize(w, start)
    initial = w.copy()
    for a, c, rev in p.moves():
        t.apply_pair(w, a, c, rev)
    np.testing.assert_array_equal(t.read(w, 1), exact)
    if w[p.banks * t.bank :].any():
        raise AssertionError("arithmetic workspace was occupied")
    # Both sums use distinct external wires. They can share one subtrajectory.
    sites = np.flatnonzero(np.indices(shape)[2].ravel() == 1)
    observables = [
        PhaseRegionMass(shape, t.k, sites),
        PhasePlaneFlux(shape, t.k, "x", 0),
    ]
    values = [
        int(exact[19:].reshape(7, -1)[:, sites].sum()),
        int(exact[20, :, :, 1].sum() - exact[21, :, :, 0].sum()),
    ]
    targets = [np.zeros(o.extra, np.uint8) for o in observables]
    for obs, target in zip(observables, targets, strict=True):
        obs.apply(w[t.bank : 2 * t.bank], target)
    for a, c, rev in p.moves(True):
        t.apply_pair(w, a, c, rev)
    np.testing.assert_array_equal(w, initial)
    assert all(
        not target[obs.width :].any()
        for obs, target in zip(observables, targets, strict=True)
    )
    decoded = [o.decode(y) for o, y in zip(observables, targets, strict=True)]
    if decoded != values:
        raise AssertionError(
            "phase readout differs from independently evolved populations"
        )
    single = readout_resources(t, n, observables[0], banks=b)
    flux = observables[1].resources()
    combined = {k: v + flux.get(k, 0) for k, v in single["gates"].items()}
    return dict(
        status="passed",
        steps=n,
        banks=b,
        forward_oracle_calls=p.calls,
        adjoint_oracle_calls=p.calls,
        prior_clean_oracle_calls_each_way=plan(n, b).calls,
        fractional_bits=t.k,
        shape_zyx=list(shape),
        observables=["downstream phase mass", "last-step downstream phase flux"],
        observed_ticks=decoded,
        independent_integer_ticks=values,
        max_float_population_error=worst,
        independent_integer_population_updates=int(exact.size * n),
        endpoint_bits_checked=t.pw * exact.size,
        input_and_all_intermediate_registers_restored=True,
        measured_bits=sum(o.width for o in observables),
        logical_qubits=single["logical_qubits"] + flux["additional_wires"],
        operations=combined,
        known_basis_preparation_X=sum(
            int(v).bit_count() for v in initial[: t.bank].ravel()
        ),
        execution="Bit-packed elementary X/CNOT/Toffoli gates on one connected circuit. Endpoint diagnostics are read-only and supply no input to later gates.",
    )


def ledger():
    cfg = Physics(nu_liquid=2.682408846068862e-6, sigma=4.971410711330917e-6)
    shape = (16, 16, 32)
    values, offset, _ = initial_conditions(shape, cfg)
    t = build(
        shape,
        cfg,
        48,
        offset,
        share_faces=True,
        recycle_workspace=True,
        phase_momentum="donor",
        compact_arithmetic=True,
    )
    bits = t.bits(1)
    t.initialize(bits, quantize(values, t.k))
    prep = int(np.bitwise_count(bits[: t.bank]).sum())
    flux = PhasePlaneFlux(t.shape, t.k, "x", 15)
    rows = []
    for b in (12, 13, 64, 1281):
        rec = readout_resources(t, 1280, flux, banks=b)
        rec["previous_clean_calls_each_way"] = plan(1280, b).calls if b >= 13 else None
        rec["assumed_exact_Toffoli_T_count"] = 7 * rec["gates"]["Toffoli"]
        rec["known_basis_preparation_X"] = prep
        rec["gates_with_preparation"] = {
            **rec["gates"],
            "X": rec["gates"]["X"] + prep,
            "depth_bound": rec["gates"]["depth_bound"] + 1,
        }
        rows.append(rec)
    cases = schedule_checks()
    return dict(
        status="passed",
        short_chain_exhaustive=cases,
        optimal_matches=sum(r["visited_calls"] == r["bfs_optimum"] for r in cases),
        full_grid_projections=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=["run", "resources"])
    cli.add_argument("output", type=Path)
    cli.add_argument("--steps", type=int, default=1280)
    cli.add_argument("--banks", type=int, default=64)
    args = cli.parse_args()
    write_status(args.output, {"status": "running"})
    try:
        rec = measure(args.steps, args.banks) if args.kind == "run" else ledger()
    except BaseException as exc:
        write_status(args.output, {"status": "failed", "reason": repr(exc)})
        raise
    write_status(args.output, rec)
