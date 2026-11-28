"""Clean reversible checkpoint schedules for a fixed sequence of timestep oracles.

Bank 0 holds the input; bank 1 receives the endpoint. Each elementary move
uses a predecessor bank and the supplied forward or adjoint timestep gate.
The schedule depends only on the number of steps and clean population banks.
"""

from functools import lru_cache
import numpy as np


class CheckpointPlan:
    def __init__(self, steps, banks=None):
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        minimum = 2 + (steps - 1).bit_length()
        if banks is None:
            banks = minimum
        if type(banks) is not int or not minimum <= banks <= steps + 1:
            raise ValueError(
                f"clean bank count must be between {minimum} and {steps + 1}"
            )
        self.steps, self.banks = steps, banks
        self._split = {}
        if banks == steps + 1:
            self.calls = 2 * steps - 1
            return

        # With p spare banks each subbridge awaiting cleanup must fit p-1.
        # The initial construction of the left checkpoint may borrow the destination.
        # All lengths on the same row are evaluated in increasing order.
        previous = np.zeros(steps + 1, np.int64)
        previous[1] = 1
        for spare in range(1, banks - 1):
            capacity = min(steps, 1 << (spare - 1))
            current = np.zeros_like(previous)
            current[1] = 1
            for n in range(2, min(steps, 2 * capacity) + 1):
                if spare >= n - 1:
                    current[n] = 2 * n - 1
                    continue
                lower, upper = max(1, n - capacity), min(capacity, n - 1)
                lefts = slice(lower, upper + 1)
                costs = (
                    current[lefts]
                    + previous[lefts]
                    + previous[n - upper : n - lower + 1][::-1]
                )
                j = int(np.argmin(costs))
                self._split[n, spare] = lower + j
                current[n] = costs[j]
            previous = current
        self.calls = int(previous[steps])

    def moves(self, inverse=False):
        def bridge(n, source, target, free, backward):
            if n == 1:
                yield source, target, backward
                return
            if len(free) >= n - 1:
                chain = (source, *free[: n - 1], target)
                # Follow the chain to its end and clear its interior. In the adjoint
                # only the last move changes direction; all other moves cancel in pairs.
                for i in range(n - 1):
                    yield chain[i], chain[i + 1], False
                yield chain[-2], target, backward
                for i in reversed(range(n - 1)):
                    yield chain[i], chain[i + 1], True
                return
            left = self._split[n, len(free)]
            middle, rest = free[0], free[1:]
            if backward:
                yield from bridge(left, source, middle, rest, False)
                yield from bridge(n - left, middle, target, rest, True)
                yield from bridge(left, source, middle, rest + (target,), True)
            else:
                yield from bridge(left, source, middle, rest + (target,), False)
                yield from bridge(n - left, middle, target, rest, False)
                yield from bridge(left, source, middle, rest, True)

        yield from bridge(self.steps, 0, 1, tuple(range(2, self.banks)), inverse)


@lru_cache(maxsize=32)
def plan(steps, banks=None):
    return CheckpointPlan(steps, banks)
