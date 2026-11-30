"""Couple the actual limited D3Q7 face current to the D3Q19 first moment."""

from fractions import Fraction

import numpy as np

from .gates import split_word
from .lattice import C7, C19, opposites
from .network import Route


def _propagate(t, words, inverse=False):
    """Gather across the bulk link or reflect at the same site, using CNOTs."""
    result = [words[0]]
    opposite = opposites(C19)
    cells = np.arange(t.n, dtype=np.int32)
    for i, c in enumerate(C19[1 : len(words)], 1):
        pos = t.positions + (1 if inverse else -1) * c[::-1]
        ok = ((pos >= 0) & (pos < t.shape)).all(axis=1)
        src = np.full(t.n, -1, np.int32)
        src[ok] = np.ravel_multi_index(pos[ok].T, t.shape)
        out = t.route(words[i], src)
        t.append(
            Route(
                np.asarray(words[opposite[i]], np.int32),
                np.asarray(out, np.int32),
                np.where(ok, -1, cells).astype(np.int32),
            )
        )
        result.append(out)
    return result


def _lift(t, delta):
    """D3Q19 linear Hermite lift with exact zeroth and first integer moments."""
    correction = [None] * 19
    used = [[] for _ in range(3)]
    for i in range(7, 19, 2):
        dot = t.lin(*((int(a), v) for a, v in zip(C19[i], delta) if a))
        plus = t.scale(dot, Fraction(1, 12))
        correction[i], correction[i + 1] = plus, t.scale(plus, -1)
        for d, a in enumerate(C19[i]):
            if a:
                used[d].append((-2 * int(a), plus))
    pairs = []
    for d in range(3):
        rest = t.lin((1, delta[d]), *used[d])
        plus = t.scale(rest, Fraction(1, 2))
        minus = t.sub(plus, rest)
        correction[2 * d + 1 : 2 * d + 3] = [plus, minus]
        pairs.extend(((-1, plus), (-1, minus)))
    correction[0] = t.lin(*pairs)
    return correction


def pressure_arrival(t, cfg, h_limited, pressure, old_rho, weighted_faces):
    """Correct isotropic pressure transported to each closed-link receiver.

    The incoming carrier is w_i [3p_y/rho_y(new) + 6(p_x-p_y)/(rho_x+rho_y)].
    Subtract w_i P_x, reuse the signed face contrast, and charge the local
    density change to the newly streamed D3Q7 bank. A bounced face has x=y.
    """
    t.stage = "closed-link pressure transport"
    drho = 1 - 1 / Fraction(str(cfg.ratio))
    new_alpha = t.add(*_propagate(t, h_limited))
    new_rho = t.add(t.constant(round(t.S / cfg.ratio)), t.scale(new_alpha, drho))
    local = t.div(t.mul(t.sub(old_rho, new_rho), pressure), new_rho)
    arrival = [t.scale(local, Fraction(1, 3))]
    opposite = opposites(C19)
    sites = np.arange(t.n, dtype=np.int32)
    for i, direction in enumerate(C19[1:], 1):
        source = t.positions - direction[::-1]
        inside = ((source >= 0) & (source < t.shape)).all(axis=1)
        face = t.route(weighted_faces[opposite[i] - 1], np.where(inside, sites, -1))
        arrival.append(t.scale(t.add(local, face), Fraction(1, 18 if i < 7 else 36)))
    return arrival, new_rho


def couple(
    t, cfg, f_post, h_limited, alpha, velocity, scheme, *, arrival=None, rho=None
):
    """Lift a closed-face excess mass flux into the population bank before streaming."""
    t.stage = "provisional streamed D3Q19 moment"
    streamed = _propagate(t, f_post)
    if arrival is not None:
        streamed = [t.add(v, q) for v, q in zip(streamed, arrival, strict=True)]
    moment = [
        t.lin(*((int(a), v) for a, v in zip(column, streamed) if a)) for column in C19.T
    ]
    zero = t.constant(0)
    drho = Fraction(1) - 1 / Fraction(str(cfg.ratio))
    alpha_terms = [(1, alpha)]
    impulses = [[] for _ in range(3)]
    t.stage = "limited phase mass and momentum face flux"
    for d, c in enumerate(C7[1::2]):
        i = 2 * d + 1
        valid = ((t.positions + c[::-1]) < t.shape).all(axis=1)
        mask = np.where(valid, np.arange(t.n), -1).astype(np.int32)
        flux = t.route(t.sub(h_limited[i], t.neighbour(h_limited[i + 1], c)), mask)
        if rho is None:
            alpha_terms.extend(((1, t.neighbour(flux, -c, "zero")), (-1, flux)))
        adv = t.mul(alpha, velocity[d])
        adv_face = t.scale(t.add(adv, t.neighbour(adv, c)), Fraction(1, 2))
        excess = t.scale(t.sub(flux, t.route(adv_face, mask)), drho)
        negative = excess[-1:] if t.compact_arithmetic else t.lt(excess, zero)
        for v, terms in zip(moment, impulses):
            impulse = t.mul(excess, t.sub(v, t.neighbour(v, c)))
            if scheme == "centered":
                left = right = t.scale(impulse, Fraction(1, 2))
            elif t.compact_arithmetic:
                left, right = t.call(split_word(t.width), negative, impulse)
            else:
                left = t.where(negative, impulse, zero)
                right = t.sub(impulse, left)
            terms.extend((left, t.neighbour(right, -c, "zero")))
    t.stage = "density division and D3Q19 moment lift"
    if rho is None:
        rho = t.add(
            t.constant(round(t.S / cfg.ratio)), t.scale(t.lin(*alpha_terms), drho)
        )
    delta = [t.div(t.add(*terms), rho) for terms in impulses]
    corrected = _lift(t, delta)
    if arrival is not None:
        corrected = [t.add(v, q) for v, q in zip(corrected, arrival, strict=True)]
    lifted = _propagate(t, corrected, inverse=True)
    return [t.add(v, inc) for v, inc in zip(f_post, lifted, strict=True)]
