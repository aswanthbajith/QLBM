"""Independently compare complete reversible schedules with both older gates and fluid equations."""

import argparse
from collections import deque
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from milestone38.dam_break import write_status
from milestone38.evolution import resources, calls
from milestone38.gates import product
from milestone38.integer_check import block_reference
from milestone38.reference import step as classical
from milestone38.solver import quantize
from milestone38.step import Physics, build
from milestone38.validation import fixture
from qlbm.multiphase.checkpoints import plan

HORIZONS = (1, 2, 4, 8, 16, 32, 64)


def checksum(arr):
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def form_ticks(t, name):
    return quantize(fixture(name, t.shape), t.k)


def run_clean(t, ticks, n, budget=None):
    pattern = plan(n, budget)
    register = t.bits(pattern.banks - 1)
    t.initialize(register, ticks)
    initial = register[: t.bank].copy()
    for a, b, rev in pattern.moves():
        t.apply_pair(register, a, b, rev)
    out = t.read(register, 1)
    np.testing.assert_array_equal(register[: t.bank], initial)
    if register[2 * t.bank :].any():
        raise AssertionError("temporary banks or gates failed to uncompute")
    for a, b, rev in pattern.moves(True):
        t.apply_pair(register, a, b, rev)
    if register[t.bank :].any():
        raise AssertionError("adjoint failed to restore an empty destination")
    np.testing.assert_array_equal(register[: t.bank], initial)
    return out


def gate_ladder(phase_momentum="baseline", compact_arithmetic=False):
    cfg = Physics(gravity=0)
    t = build(
        (4, 4, 4),
        cfg,
        48,
        share_faces=True,
        phase_momentum=phase_momentum,
        compact_arithmetic=compact_arithmetic,
        recycle_workspace=compact_arithmetic,
    )
    orig = build(t.shape, cfg, t.k, phase_momentum=phase_momentum)
    reference_step = classical
    if phase_momentum != "baseline":
        from functools import partial
        from phase_flux_momentum.reference import advance

        reference_step = partial(advance, scheme=phase_momentum)
    initial = form_ticks(t, "moving")
    # These three independent checks live outside the clean execution. Only orig's
    # own connected banks feed its next step. The clean circuit sees just initial.
    history = orig.bits(HORIZONS[-1])
    orig.initialize(history, initial)
    exact = initial.copy()
    ref = initial / t.S
    rows = []
    dens_min, dens_max = 1.0, 0.0
    max_errors = np.zeros(2)
    conserved = initial[19:].sum(dtype=object)
    for n in range(1, HORIZONS[-1] + 1):
        orig.advance(history, n - 1)
        words = orig.read(history, n)
        exact, _ = block_reference(orig, exact)
        np.testing.assert_array_equal(words, exact)
        ref, _ = reference_step(ref, cfg)
        e = np.abs(words / t.S - ref)
        max_errors = np.maximum(max_errors, (e[:19].max(), e[19:].max()))
        local = exact[19:].sum(axis=0)
        dens_min = min(dens_min, float(local.min() / t.S))
        dens_max = max(dens_max, float(local.max() / t.S))
        if (
            local.sum(dtype=object) != conserved
            or not 0 <= local.min() <= local.max() <= t.S
        ):
            raise AssertionError("phase conservation or bounds")
        if n in HORIZONS:
            actual = run_clean(t, initial, n)
            np.testing.assert_array_equal(actual, exact)
            if max_errors.max() > 1e-9:
                raise AssertionError(("population accuracy", n, max_errors))
            b = plan(n)
            row = resources(t, n, "budgeted", banks=b.banks)
            rows.append(
                dict(
                    steps=n,
                    output_words=actual.size,
                    sha256=checksum(actual),
                    max_f_error_through=float(max_errors[0]),
                    max_h_error_through=float(max_errors[1]),
                    integer_disagreements=0,
                    extra_banks_and_work_zero=True,
                    inverse_restored=True,
                    phase_min_through=dens_min,
                    phase_max_through=dens_max,
                    phase_mass_drift_ticks=0,
                    old_midpoint_calls=calls(n),
                    **row,
                )
            )
            print("validated", n, "calls", b.calls, flush=True)
    return dict(
        shape=t.shape,
        fractional_bits=t.k,
        case="moving",
        horizons=rows,
        independent_history_integer_words=int(initial.size * HORIZONS[-1]),
    )


def shortest(n, pebbles):
    """Breadth-first search on occupied time indices, independent of the recurrence."""
    queue = deque([(0, 0)])
    seen = {0}
    while queue:
        field, distance = queue.popleft()
        if field == 1 << (n - 1):
            return distance
        for i in range(n):
            if i and not field & (1 << (i - 1)):
                continue
            nxt = field ^ (1 << i)
            if nxt.bit_count() <= pebbles and nxt not in seen:
                queue.append((nxt, distance + 1))
                seen.add(nxt)
    return None


def structural_tests():
    bfs = []
    for n in range(1, 13):
        for b in range(plan(n).banks, min(n + 1, 8) + 1):
            scheme = plan(n, b)
            shortest_calls = shortest(n, b - 1)
            if shortest_calls is None or scheme.calls < shortest_calls:
                raise AssertionError("budget or enumerated lower bound")
            occupied = {0: 0}
            for backward in (False, True):
                moves = 0
                for src, dst, inv in scheme.moves(backward):
                    if inv:
                        assert occupied.pop(dst) == occupied[src] + 1
                    else:
                        assert dst not in occupied
                        occupied[dst] = occupied[src] + 1
                    moves += 1
                assert moves == scheme.calls
                assert occupied == ({0: 0} if backward else {0: 0, 1: n})
            bfs.append([n, b, scheme.calls, shortest_calls])
    pairs = np.array([(i, j) for i in range(-16, 16) for j in range(-16, 16)])
    ties = 0
    for k in (1, 2, 3, 4):
        w = 10
        val, flag = product(w, k, True).evaluate(pairs, verify=True).T
        s = 1 << k
        raw = pairs[:, 0] * pairs[:, 1]
        np.testing.assert_array_equal(val, (raw + s // 2) // s)
        np.testing.assert_array_equal(flag, raw % s == s // 2)
        np.testing.assert_array_equal(-val + flag, (-raw + s // 2) // s)
        ties += int(flag.sum())
    return dict(
        bfs_columns=[
            "steps",
            "banks_including_input",
            "constructed_moves",
            "shortest_moves",
        ],
        bfs=bfs,
        tested_products=len(pairs) * 4,
        halfway_products=ties,
    )


def interventions():
    cfg = Physics(gravity=0)
    results = {}
    # Equal initial f under different h, and equal initial h under different f.
    # The pure-phase and zero-sigma controls remove the respective physical link.
    for label, settings, names in (
        ("physical", cfg, ("moving", "curved", "flat", "gas_shear", "liquid_shear")),
        ("zero_sigma", replace(cfg, sigma=0), ("curved", "flat")),
        (
            "equal_material",
            replace(cfg, ratio=1, mu_ratio=1),
            ("gas_shear", "liquid_shear"),
        ),
    ):
        t = build((4, 4, 4), settings, 48, share_faces=True)
        paired = {}
        for name in names:
            ticks = form_ticks(t, name)
            bits = run_clean(t, ticks, 8)
            ref = ticks / t.S
            for _ in range(8):
                ref, _ = classical(ref, settings)
            paired[name] = (bits / t.S, ref)
            if np.max(abs(bits / t.S - ref)) > 1e-9:
                raise AssertionError("coupled population sensitivity failed")
        results[label] = {}
        for a, b, tag, subset in (
            ("moving", "curved", "velocity_to_h", slice(19, None)),
            ("curved", "flat", "curvature_to_f", slice(0, 19)),
            ("gas_shear", "liquid_shear", "material_to_f", slice(0, 19)),
        ):
            if a in paired and b in paired:
                deltas = [(x[subset] - y[subset]) for x, y in zip(paired[a], paired[b])]
                results[label][tag] = dict(
                    gate=float(np.max(abs(deltas[0]))),
                    reference=float(np.max(abs(deltas[1]))),
                    response_field_error=float(np.max(abs(deltas[0] - deltas[1]))),
                )
    assert all(x["gate"] > 1e-9 for x in results["physical"].values())
    assert results["zero_sigma"]["curvature_to_f"]["gate"] == 0
    assert results["equal_material"]["material_to_f"]["gate"] == 0
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("check", choices=["structure", "ladder", "interventions"])
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    write_status(a.output, dict(status="running"))
    try:
        data = {
            "ladder": gate_ladder,
            "structure": structural_tests,
            "interventions": interventions,
        }[a.check]()
    except BaseException as exc:
        write_status(a.output, dict(status="failed", error=str(exc)))
        raise
    write_status(a.output, dict(status="completed", **data))
