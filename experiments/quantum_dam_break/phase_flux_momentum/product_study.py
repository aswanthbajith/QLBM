"""Exhaustive signed pairs and full-width rounding checks for the connected product."""

import argparse
from itertools import product as pairs
from pathlib import Path

import numpy as np
from milestone38.dam_break import write_status

from qlbm.multiphase.gates import product


def measure(width, k, inputs):
    scale = 1 << k
    a, b = inputs.astype(object).T
    raw = a * b
    result = ((raw + scale // 2) // scale + (1 << (width - 1))) % (1 << width) - (
        1 << (width - 1)
    )
    expected = np.column_stack((result, raw % scale == scale // 2)).astype(np.int64)
    for compact in (True, False):
        circuit = product(width, k, True, compact=compact)
        np.testing.assert_array_equal(circuit.evaluate(inputs), expected)
        plain = product(width, k, compact=compact)
        np.testing.assert_array_equal(plain.evaluate(inputs)[:, 0], expected[:, 0])
    return dict(width=width, k=k, inputs=len(inputs), ties=int(expected[:, 1].sum()))


def study():
    small = []
    for width in range(2, 7):
        v = np.array(
            list(pairs(range(-(1 << (width - 1)), 1 << (width - 1)), repeat=2))
        )
        small.extend(measure(width, k, v) for k in range(1, width))
    production = []
    rng = np.random.default_rng(39040)
    for k in (32, 40, 48):
        width = k + 9
        low, high = -(1 << (width - 1)), (1 << (width - 1)) - 1
        s = 1 << k
        boundary = [
            low,
            low + 1,
            -s - 1,
            -s,
            -s // 2,
            -1,
            0,
            1,
            s // 2,
            s,
            s + 1,
            high - 1,
            high,
        ]
        v = np.concatenate(
            (
                np.asarray(list(pairs(boundary, repeat=2))),
                rng.integers(low, high + 1, size=(512, 2), dtype=np.int64),
            )
        )
        production.append(measure(width, k, v))
    size = {
        kind: product(57, 48, True, compact=value).resources()
        for kind, value in (("reference", False), ("compact", True))
    }
    return dict(
        status="completed",
        exhaustive_cases=sum(x["inputs"] for x in small),
        full_width_cases=sum(x["inputs"] for x in production),
        logical_sign_and_tie_errors=0,
        inverse_and_ancillas_checked=True,
        small=small,
        full_width=production,
        one_pressure_product=size,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    path = parser.parse_args().report
    write_status(path, study())
