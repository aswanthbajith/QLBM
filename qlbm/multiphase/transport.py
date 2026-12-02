"""Lift QCFD-Lab cyclic line swaps onto closed, signed population-word orbits."""

from functools import lru_cache
import numpy as np
from numba import njit
from qlbm.components.lqlga.streaming import logarithmic_depth_streaming_line_swaps
from qlbm.multiphase.lattice import C19, C7
from .lattice import closed_links


@lru_cache(maxsize=6)
def layers(shape):
    n = int(np.prod(shape))
    result = []
    for directions, base in ((C19, 0), (C7, 19 * n)):
        count = len(directions) * n
        links, reverse, _ = closed_links(shape, directions)
        permutation = reverse[links[:count]]
        used = np.zeros(count, bool)
        for slot in range(count):
            if used[slot]:
                continue
            orbit = []
            j = slot
            while not used[j]:
                used[j] = True
                orbit.append(base + j)
                j = int(permutation[j])
            for level, pairs in enumerate(
                logarithmic_depth_streaming_line_swaps(len(orbit), False)
            ):
                if level == len(result):
                    result.append([])
                result[level].extend((orbit[a], orbit[b]) for a, b in pairs)
    return tuple(np.asarray(layer, np.int32).reshape(-1, 2) for layer in result)


@njit(cache=True)
def apply_layer(bits, base, n, width, pairs):
    for i in range(len(pairs)):
        a, b = pairs[i]
        da, ca = divmod(a, n)
        db, cb = divmod(b, n)
        for j in range(width):
            left = base + da * width + j
            right = base + db * width + j
            a_bit = bits[left, ca // 64] >> np.uint64(ca % 64)
            b_bit = bits[right, cb // 64] >> np.uint64(cb % 64)
            different = (a_bit ^ b_bit) & np.uint64(1)
            bits[left, ca // 64] ^= different << np.uint64(ca % 64)
            bits[right, cb // 64] ^= different << np.uint64(cb % 64)
