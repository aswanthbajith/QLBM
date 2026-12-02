"""D3Q19/D3Q7 lattice conventions and closed-wall topology shared with the baseline."""

import numpy as np

CS2 = 1 / 3
C7 = np.array(
    [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
)
C19 = np.vstack(
    [
        C7,
        [
            (1, 1, 0),
            (-1, -1, 0),
            (1, -1, 0),
            (-1, 1, 0),
            (1, 0, 1),
            (-1, 0, -1),
            (1, 0, -1),
            (-1, 0, 1),
            (0, 1, 1),
            (0, -1, -1),
            (0, 1, -1),
            (0, -1, 1),
        ],
    ]
)
W7 = np.array([0.25] + [0.125] * 6)
W19 = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12)


def opposites(c):
    return np.array([np.flatnonzero(np.all(c == -v, axis=1))[0] for v in c])


def moment_basis(c):
    """Independent polynomial rows, first mass/momentum, then trace and deviatoric stress."""
    x, y, z = np.asarray(c).T
    candidates = [
        np.ones(len(c)),
        x,
        y,
        z,
        x * x + y * y + z * z,
        x * x - y * y,
        y * y - z * z,
        x * y,
        x * z,
        y * z,
    ]
    candidates += [
        x**i * y**j * z**k for i in range(3) for j in range(3) for k in range(3)
    ]
    rows = []
    for v in candidates:
        v = v.astype(float).copy()
        for r in rows:
            v -= np.dot(v, r) * r
        norm = np.linalg.norm(v)
        if norm > 1e-9:
            rows.append(v / norm)
        if len(rows) == len(c):
            break
    return np.stack(rows)


M19 = moment_basis(C19)
M7 = moment_basis(C7)


def neighbors(a):
    pad = np.pad(a, 1, mode="edge")
    return np.stack(
        [
            pad[tuple(slice(1 + d, 1 + d + s) for d, s in zip(v[::-1], a.shape))]
            for v in C19
        ]
    )


def closed_links(shape, directions):
    """Return link involutions and exterior population slots of the six-wall tank."""
    n = int(np.prod(shape))
    q = len(directions)
    dim = n * (1 << (q - 1).bit_length())
    links = np.arange(dim)
    reverse = np.arange(dim)
    walls = []
    loc = np.indices(shape).reshape(3, -1).T
    pos = np.arange(n)
    opp = opposites(directions)
    for i, v in enumerate(directions):
        dst = loc + v[::-1]
        valid = np.all((dst >= 0) & (dst < shape), axis=1)
        src = i * n + pos
        reverse[src] = opp[i] * n + pos
        links[src[valid]] = opp[i] * n + np.ravel_multi_index(dst[valid].T, shape)
        walls.extend(src[~valid])
    return links, reverse, np.asarray(walls, int)
