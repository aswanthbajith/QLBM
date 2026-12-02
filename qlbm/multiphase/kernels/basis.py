"""Bit packing and elementary gate execution shared by signed-register circuits."""

import numpy as np
from numba import njit


@njit(cache=True)
def _execute(gates, wires):
    for j in range(gates.shape[0]):
        t, a, b = gates[j]
        for k in range(wires.shape[1]):
            v = np.uint64(0xFFFFFFFFFFFFFFFF) if a < 0 else wires[a, k]
            if b >= 0:
                v &= wires[b, k]
            wires[t, k] ^= v


def pack_words(z, offset, values, width):
    values = np.asarray(values, dtype=np.int64)
    if values.ndim == 1:
        values = values[:, None]
    n = len(values)
    for i in range(values.shape[1]):
        for j in range(width):
            v = ((values[:, i] >> j) & 1).astype(np.uint8)
            z[offset + i * width + j] = np.packbits(
                np.pad(v, (0, (-n) % 64)), bitorder="little"
            ).view("<u8")


def read_words(z, offset, n, count, width):
    bits = (
        np.unpackbits(
            z[offset : offset + count * width].view(np.uint8), axis=1, bitorder="little"
        )[:, :n]
        .T.reshape(n, count, width)
        .astype(np.int64)
    )
    weights = 1 << np.arange(width, dtype=np.int64)
    weights[-1] *= -1
    return bits @ weights


def signed_range(x, w):
    return np.all((x >= -(1 << (w - 1))) & (x < (1 << (w - 1))))


def append_gates(qc, gates):
    for t, a, b in gates:
        if a < 0:
            qc.x(int(t))
        elif b < 0:
            qc.cx(int(a), int(t))
        else:
            qc.ccx(int(a), int(b), int(t))
