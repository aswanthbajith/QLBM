"""Single evaluation of each oriented density contrast and rounded pressure product."""

import numpy as np

from .gates import product
from .network import Route


def pressure_faces(t, directions, rho, pressure):
    """Route canonical face words to both endpoints, including partially clamped diagonals."""
    positive, negative = {}, {}
    for direction in directions:
        key = tuple(map(int, direction))
        if key < (0, 0, 0):
            continue
        other_rho = t.neighbour(rho, direction)
        q = t.div(t.sub(other_rho, rho), t.add(other_rho, rho))
        psum = t.add(pressure, t.neighbour(pressure, direction))
        weighted, tie = t.call(
            product(t.width, t.k, with_tie=True, compact=t.compact_arithmetic), q, psum
        )
        positive[key] = (q, weighted)
        negative[key] = (t.scale(q, -1), t.lin((-1, weighted), (1, tie)))

    result = [[], []]
    cells = np.arange(t.n, dtype=np.int32)
    for direction in directions:
        neighbor = np.clip(t.positions + direction[::-1], 0, np.asarray(t.shape) - 1)
        order = np.ravel_multi_index(neighbor.T, t.shape).astype(np.int32)
        delta = (neighbor - t.positions)[:, ::-1]
        outputs = [t.allocate(t.width), t.allocate(t.width)]
        for offset in np.unique(delta, axis=0):
            key = tuple(map(int, offset))
            if key == (0, 0, 0):
                continue
            keep = np.all(delta == offset, axis=1)
            if key > (0, 0, 0):
                words, sources = positive[key], cells
            else:
                words, sources = negative[tuple(-x for x in key)], order
            routing = np.where(keep, sources, -1).astype(np.int32)
            for word, out in zip(words, outputs, strict=True):
                t.append(
                    Route(
                        np.asarray(word, np.int32), np.asarray(out, np.int32), routing
                    )
                )
        for field, out in zip(result, outputs, strict=True):
            field.append(out)
    return result
