"""Audit the space/time cost of keeping or reversibly recomputing population banks."""

import argparse
from pathlib import Path
from dataclasses import asdict
import numpy as np

from .dam_break import initial_conditions, write_status
from .evolution import bank_count, schedule, resources
from .step import Physics, build
from .solver import quantize
from .validation import fixture
from .reference import step as float_step


def compare():
    cfg = Physics(gravity=0)
    small = build((4, 4, 4), cfg, 48)
    tests = []
    for n in (3, 5, 8):
        ticks = quantize(fixture("moving", small.shape), 48)
        ref = ticks / small.S
        for _ in range(n):
            ref, _ = float_step(ref, cfg)
        outputs = []
        for mode in ("history", "pebbled"):
            registers = small.bits(bank_count(n, mode) - 1)
            small.initialize(registers, ticks)
            initial = registers.copy()
            for a, b, reverse in schedule(n, mode):
                small.apply_pair(registers, a, b, reverse)
            outputs.append(small.read(registers, n if mode == "history" else 1))
            if mode == "pebbled" and np.any(registers[2 * small.bank :]):
                raise AssertionError("temporary registers were not uncomputed")
            for a, b, reverse in schedule(n, mode, inverse=True):
                small.apply_pair(registers, a, b, reverse)
            np.testing.assert_array_equal(registers, initial)
        np.testing.assert_array_equal(outputs[0], outputs[1])
        error = float(np.max(abs(outputs[1] / small.S - ref)))
        if error > 1e-10:
            raise AssertionError("pebbled path diverged from independent equations")
        tests.append(
            dict(
                steps=n,
                equal_output_words=ticks.size,
                max_population_error=error,
                inverse_restored_all_bits=True,
                temporary_registers_clean=True,
                history=resources(small, n),
                pebbled=resources(small, n, "pebbled"),
            )
        )
    full = Physics(nu_liquid=2.682408846068862e-6, sigma=4.971410711330917e-6)
    _, offset, _ = initial_conditions((16, 16, 32), full)
    production = build((16, 16, 32), full, 48, offset)
    return dict(
        numerical_pass=True,
        verified=tests,
        full_scale_resource_projection={
            "config": asdict(full),
            "history": resources(production, 1280),
            "pebbled": resources(production, 1280, "pebbled"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    write_status(args.report, compare())
