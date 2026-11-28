"""Independently check the in-step register allocator, its physical cost and its adjoint."""

import argparse
from pathlib import Path
import numpy as np
from qlbm.multiphase import Physics, build, quantize
from qlbm.multiphase.evolution import resources
from milestone38.dam_break import initial_conditions, write_status
from milestone38.integer_check import block_reference
from milestone38.coherence import verify as interference
from milestone38.reference import step
from milestone38.validation import fixture
from .verify import run_clean


def verify():
    trials = []
    for k in (32, 40, 48):
        shape = (2, 2, 4) if k < 48 else (4, 4, 4)
        cfg = Physics(gravity=0)
        baseline = build(shape, cfg, k)
        optimized = build(shape, cfg, k, share_faces=True, recycle_workspace=True)
        for name, n in (
            ("random", 4),
            ("limiter", 4),
            ("moving", 16 if k == 48 else 4),
        ):
            initial = quantize(fixture(name, shape), k)
            exact = initial.copy()
            ref = initial / optimized.S
            for _ in range(n):
                wanted, flag = block_reference(baseline, exact)
                observed, new_flag = block_reference(optimized, exact)
                np.testing.assert_array_equal(wanted, observed)
                if flag != new_flag:
                    raise ArithmeticError("flux correction activation changed")
                exact = wanted
                ref, _ = step(ref, cfg)
            actual = run_clean(optimized, initial, n)
            np.testing.assert_array_equal(actual, exact)
            error = float(np.max(abs(actual / optimized.S - ref)))
            if error > (1e-7 if k == 32 else 1e-8):
                raise ArithmeticError("floating population comparison failed")
            trials.append(
                dict(
                    k=k,
                    shape=shape,
                    steps=n,
                    initial=name,
                    float_error=error,
                    no_integer_mismatches=True,
                    all_intermediates_clean=True,
                    adjoint_pass=True,
                )
            )
    # Dirty targets test the full XOR/stream unitary beyond the clean-bank contract.
    t = optimized
    x = t.bits(2)
    t.initialize(x, quantize(fixture("moving", t.shape), t.k))
    rng = np.random.default_rng(39)
    x[t.bank : 2 * t.bank] = rng.bit_generator.random_raw(x[t.bank : 2 * t.bank].shape)
    saved = x.copy()
    t.apply_pair(x, 0, 1)
    t.apply_pair(x, 0, 1, True)
    np.testing.assert_array_equal(x, saved)
    config = Physics(nu_liquid=2.682408846068862e-6, sigma=4.971410711330917e-6)
    _, offset, _ = initial_conditions((16, 16, 32), config)
    circuits = {}
    for name, shared, recycle in (
        ("m38", False, False),
        ("shared", True, False),
        ("recycled", True, True),
    ):
        full = build(
            (16, 16, 32),
            config,
            48,
            offset,
            share_faces=shared,
            recycle_workspace=recycle,
        )
        step_cost = full.resources()
        circuits[name] = dict(
            one_step=step_cost,
            allocation=getattr(full, "allocation", None),
            storage_1280={
                mode: resources(full, 1280, mode)
                for mode in ("history", "pebbled", "budgeted")
            },
        )
    return dict(
        status="completed",
        cases=trials,
        dirty_target_inverse_pass=True,
        production_costs=circuits,
        sparse_interference=interference(
            steps=8, storage="budgeted", share_faces=True, recycle_workspace=True
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    write_status(a.report, dict(status="running"))
    try:
        result = verify()
    except BaseException as e:
        write_status(a.report, dict(status="failed", error=str(e)))
        raise
    write_status(a.report, result)
