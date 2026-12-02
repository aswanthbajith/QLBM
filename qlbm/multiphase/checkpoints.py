"""Reversible checkpoint schedules for coupled population timesteps on a line."""

from functools import lru_cache

import numpy as np


def _bank_budget(steps, banks, *, visit):
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    minimum = 1 + steps.bit_length() if visit else 2 + (steps - 1).bit_length()
    if banks is None:
        return minimum
    if type(banks) is not int or not minimum <= banks <= steps + 1:
        raise ValueError(f"bank count must be between {minimum} and {steps + 1}")
    return banks


def _clean_cost_rows(steps, banks, splits):
    """Yield costs for leaving just the initial state and a final population bank."""
    previous = np.zeros(steps + 1, np.int64)
    previous[1] = 1
    yield 2, previous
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
            # The first left bridge can borrow the destination. The reverse left
            # bridge and the right bridge must preserve their occupied endpoints.
            costs = (
                current[lefts]
                + previous[lefts]
                + previous[n - upper : n - lower + 1][::-1]
            )
            j = int(np.argmin(costs))
            splits[n, spare] = lower + j
            current[n] = costs[j]
        yield spare + 2, current
        previous = current


def _bridge(splits, n, source, target, free, backward):
    if n == 1:
        yield source, target, backward
        return
    if len(free) >= n - 1:
        chain = (source, *free[: n - 1], target)
        for i in range(n - 1):
            yield chain[i], chain[i + 1], False
        yield chain[-2], target, backward
        for i in reversed(range(n - 1)):
            yield chain[i], chain[i + 1], True
        return
    left = splits[n, len(free)]
    middle, rest = free[0], free[1:]
    if backward:
        yield from _bridge(splits, left, source, middle, rest, False)
        yield from _bridge(splits, n - left, middle, target, rest, True)
        yield from _bridge(splits, left, source, middle, rest + (target,), True)
    else:
        yield from _bridge(splits, left, source, middle, rest + (target,), False)
        yield from _bridge(splits, n - left, middle, target, rest, False)
        yield from _bridge(splits, left, source, middle, rest, True)


class CheckpointPlan:
    """Leave a clean final population bank available for further evolution."""

    def __init__(self, steps, banks=None):
        self.banks = _bank_budget(steps, banks, visit=False)
        self.steps = steps
        self._split = {}
        if self.banks == steps + 1:
            self.calls = 2 * steps - 1
            return
        for _, costs in _clean_cost_rows(steps, self.banks, self._split):
            self.calls = int(costs[steps])

    def moves(self, inverse=False):
        """Generate population-bank oracle applications."""
        yield from _bridge(
            self._split, self.steps, 0, 1, tuple(range(2, self.banks)), inverse
        )


class ObservableCheckpointPlan:
    """Visit the endpoint, copy an observable, then undo the exact visiting sequence."""

    def __init__(self, steps, banks=None):
        self.banks = _bank_budget(steps, banks, visit=True)
        self.steps = steps
        self._clean = {}
        self._visit = {}
        if self.banks == steps + 1:
            self.calls = steps
            return
        previous = np.zeros(steps + 1, np.int64)
        previous[1] = 1
        for used, clean in _clean_cost_rows(steps, self.banks, self._clean):
            if used == 2:
                continue
            current = np.zeros_like(previous)
            # With a retained starting bank, b total banks can visit 2^(b-1)-1
            # steps. Holding the left checkpoint reduces the next budget by one.
            capacity = 1 << (used - 2)
            for n in range(1, min(steps, 2 * capacity - 1) + 1):
                if n < used:
                    current[n] = n
                    continue
                lower, upper = max(1, n - capacity + 1), min(n - 1, capacity)
                costs = (
                    clean[lower : upper + 1] + previous[n - upper : n - lower + 1][::-1]
                )
                j = int(np.argmin(costs))
                self._visit[n, used] = lower + j
                current[n] = costs[j]
            previous = current
        self.calls = int(previous[steps])

    def _moves(self, n, source, target, free, backward):
        if n <= len(free) + 1:
            chain = (source, *free[: n - 1], target)
            for i in reversed(range(n)) if backward else range(n):
                yield chain[i], chain[i + 1], backward
            return
        left = self._visit[n, len(free) + 2]
        middle, rest = free[0], free[1:]
        if backward:
            yield from self._moves(n - left, middle, target, rest, True)
            yield from _bridge(
                self._clean, left, source, middle, rest + (target,), True
            )
        else:
            yield from _bridge(
                self._clean, left, source, middle, rest + (target,), False
            )
            yield from self._moves(n - left, middle, target, rest, False)

    def moves(self, inverse=False):
        """Leave the endpoint in bank one until the observable has been copied."""
        yield from self._moves(self.steps, 0, 1, tuple(range(2, self.banks)), inverse)


@lru_cache(maxsize=32)
def plan(steps, banks=None):
    return CheckpointPlan(steps, banks)


@lru_cache(maxsize=32)
def readout_plan(steps, banks=None):
    return ObservableCheckpointPlan(steps, banks)
