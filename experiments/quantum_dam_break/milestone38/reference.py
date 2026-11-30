"""Independent floating-point transcription of the M28 discrete equations.

This module imports no milestone, gate, collision, or transport code. Its dense
orthonormal collision, scalar face limiter and pull streamer serve as a numerical
reference for the word-register circuit.
"""

from functools import lru_cache
import numpy as np

C = np.array(
    [
        (0, 0, 0),
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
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
    ]
)
W = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12)
V = np.array([1 / 4] + [1 / 8] * 6)


def shifted(field, c):
    result = field
    for axis, delta in enumerate(c[::-1]):
        if delta:
            ix = np.arange(field.shape[axis]) + delta
            result = result.take(ix.clip(0, field.shape[axis] - 1), axis=axis)
    return result


def derivatives(field):
    ns = np.stack([shifted(field, c) for c in C])
    grad = np.einsum("id,i,i...->d...", C, W, ns) * 3
    lap = 6 * (np.einsum("i,i...->...", W, ns) - field)
    return grad, lap


def dense_basis():
    x, y, z = C.T
    modes = np.stack(
        [
            np.ones(19),
            x,
            y,
            z,
            x * x + y * y + z * z,
            x * x - y * y,
            y * y - z * z,
            x * y,
            x * z,
            y * z,
        ],
        axis=1,
    )
    return np.linalg.qr(modes, mode="complete")[0].T


@lru_cache(maxsize=8)
def edges(shape):
    records = []
    coords = np.arange(np.prod(shape)).reshape(shape)
    for i in range(3):
        ax = 2 - i
        left, right = [slice(None)] * 3, [slice(None)] * 3
        left[ax], right[ax] = slice(None, -1), slice(1, None)
        records.append(
            (1 + 2 * i, coords[tuple(left)].ravel(), coords[tuple(right)].ravel())
        )
    return records


def conservative(h):
    v = h.reshape(7, -1)
    a = v.sum(axis=0)
    low, high = a.copy(), a.copy()
    faces = []
    for direction, l, r in edges(h.shape[1:]):
        flux = v[direction, l] - v[direction + 1, r]
        diff = (a[l] - a[r]) / 8
        high[l] -= flux
        high[r] += flux
        low[l] -= diff
        low[r] += diff
        faces.append((direction, l, r, flux - diff))
    if np.min(high) >= -1e-14 and np.max(high) <= 1 + 1e-14:
        return h, 0
    gain, loss = np.zeros_like(a), np.zeros_like(a)
    for _, l, r, d in faces:
        gain[l] += np.maximum(-d, 0)
        gain[r] += np.maximum(d, 0)
        loss[l] += np.maximum(d, 0)
        loss[r] += np.maximum(-d, 0)
    up = np.divide(1 - low, gain, out=np.ones_like(a), where=gain > 0).clip(0, 1)
    down = np.divide(low, loss, out=np.ones_like(a), where=loss > 0).clip(0, 1)
    out = v.copy()
    hits = 0
    for i, l, r, d in faces:
        factor = np.where(d > 0, np.minimum(down[l], up[r]), np.minimum(up[l], down[r]))
        change = (factor - 1) * d / 2
        out[i, l] += change
        out[i + 1, r] -= change
        out[0, l] -= change
        out[0, r] += change
        hits += np.count_nonzero(abs(change) > 1e-14)
    return out.reshape(h.shape), int(hits)


def pull(values, directions):
    shape = values.shape[1:]
    grid = np.indices(shape)
    out = np.empty_like(values)
    for i, c in enumerate(directions):
        src = grid - c[::-1, None, None, None]
        valid = np.ones(shape, bool)
        for axis, n in enumerate(shape):
            valid &= (src[axis] >= 0) & (src[axis] < n)
        opposite = np.flatnonzero((directions == -c).all(axis=1))[0]
        out[i] = values[opposite]
        out[i][valid] = values[i][tuple(src[:, valid])]
    return out


def macroscopic(populations, cfg, *, link_pressure=False, paired_capillary=False):
    """Compute the half-force velocity and acceleration independently of the gates."""
    f, h = populations[:19], populations[19:]
    a, p = h.sum(axis=0), f.sum(axis=0)
    j = np.einsum("id,i...->d...", C, f)
    rho = a + (1 - a) / cfg.ratio
    mu = cfg.nu_liquid * (a + (1 - a) / cfg.mu_ratio)
    nu = mu / rho
    grad, lap = derivatives(a)
    chemical = (
        48 * cfg.sigma / cfg.xi * a * (a - 1) * (a - 0.5)
        - 1.5 * cfg.sigma * cfg.xi * lap
    )
    accel = chemical * grad / rho
    if paired_capillary:
        accel = np.zeros_like(j)
        grid = np.indices(a.shape)
    accel[2] -= cfg.gravity
    density_grad = np.zeros_like(j)
    for c, w in zip(C[1:], W[1:]):
        d = shifted(rho, c)
        q = w * (d - rho) / (d + rho)
        v = c[:, None, None, None] * q
        if not link_pressure:
            accel -= v * (shifted(p, c) + p)
        if paired_capillary:
            valid = np.ones(a.shape, bool)
            for axis, offset in enumerate(c[::-1]):
                valid &= (grid[axis] + offset >= 0) & (
                    grid[axis] + offset < a.shape[axis]
                )
            jump = (shifted(a, c) - a) * (shifted(chemical, c) + chemical) / 2
            accel += 6 * w * c[:, None, None, None] * (jump * valid / (d + rho))
        density_grad += 6 * v
    predictor = j + 0.5 * accel
    du = np.stack([derivatives(u)[0] for u in predictor])
    accel += nu * np.einsum("ij...,j...->i...", du + du.swapaxes(0, 1), density_grad)
    u = j + 0.5 * accel
    return a, p, nu, grad, accel, u


def collide(
    populations,
    cfg,
    background_offset=None,
    *,
    link_pressure=False,
    paired_capillary=False,
):
    f, h = populations[:19], populations[19:]
    a, p, nu, grad, accel, u = macroscopic(
        populations, cfg, link_pressure=link_pressure, paired_capillary=paired_capillary
    )
    cu = np.einsum("id,d...->i...", C, u)
    eq = W[:, None, None, None] * (
        p + 3 * cu + 4.5 * cu**2 - 1.5 * np.sum(u * u, axis=0)
    )
    force = 3 * W[:, None, None, None] * np.einsum("id,d...->i...", C, accel)
    M = dense_basis()
    rates = np.full((19, *a.shape), 1.2)
    rates[:4] = 0
    rates[4] = 1
    rates[5:10] = 1 / (0.5 + 3 * nu)
    modes = np.einsum("ij,j...->i...", M, eq - f - force / 2)
    ff = f + force + np.einsum("ji,j...->i...", M, rates * modes)
    if background_offset is not None:
        ff = ff + background_offset

    norm = np.sqrt(np.sum(grad**2, axis=0))
    normal = np.divide(grad, norm, out=np.zeros_like(grad), where=norm > 1e-10)
    eqh = V[:, None, None, None] * a * (1 + 4 * cu[:7])
    src = (
        (4 / cfg.xi)
        * a
        * (1 - a)
        * V[:, None, None, None]
        * np.einsum("id,d...->i...", C[:7], normal)
    )
    hh = h + (eqh - h) / cfg.tau_phase + (1 - 0.5 / cfg.tau_phase) * src
    hh, hits = conservative(hh)
    return ff, hh, u, hits


def step(populations, cfg, background_offset=None):
    ff, hh, _, hits = collide(populations, cfg, background_offset)
    return np.concatenate((pull(ff, C), pull(hh, C[:7]))), hits
