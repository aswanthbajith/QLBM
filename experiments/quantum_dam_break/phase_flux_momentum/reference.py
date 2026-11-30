"""Independent dense collision, closed-face conservative target and momentum balance."""

import numpy as np
from milestone38.reference import C, W, collide, edges, pull


def moment(f):
    return np.einsum("id,i...->d...", C, f)


def advance(
    values,
    cfg,
    background=None,
    scheme="donor",
    *,
    diagnostics=False,
    pressure_transport="original",
    paired_capillary=False,
):
    if scheme not in ("baseline", "centered", "donor"):
        raise ValueError("unknown phase momentum scheme")
    if pressure_transport not in ("original", "balanced"):
        raise ValueError("unknown pressure transport")
    link_pressure = pressure_transport == "balanced" and cfg.ratio != 1
    f, h, u, hits = collide(
        values,
        cfg,
        background,
        link_pressure=link_pressure,
        paired_capillary=paired_capillary,
    )
    provisional, phase = pull(f, C), pull(h, C[:7])
    alpha = values[19:].sum(axis=0)
    rho_old = alpha + (1 - alpha) / cfg.ratio
    rho_new = 1 / cfg.ratio + (1 - 1 / cfg.ratio) * phase.sum(axis=0)
    if link_pressure:
        P = values[:19].sum(axis=0)
        pi = rho_old * P
        w = W[:, None, None, None]

        def incoming(field):
            return pull(np.broadcast_to(field, f.shape), C)

        carrier = pi / rho_new + 2 * (incoming(pi) - pi) / (incoming(rho_old) + rho_old)
        adjusted = pull(f - w * P, C) + w * carrier
        if diagnostics:
            pressure_moment = moment(adjusted - provisional)
        provisional = adjusted
    raw = moment(provisional)
    rho_adv = rho_old.ravel().copy()
    divergence = np.zeros_like(raw).reshape(3, -1)
    vel = raw.reshape(3, -1)
    for d, (i, left, right) in enumerate(edges(alpha.shape)):
        adv = (alpha * u[d]).ravel()
        a = (adv[left] + adv[right]) / 2
        q = h[i].ravel()[left] - h[i + 1].ravel()[right]
        contrast = 1 - 1 / cfg.ratio
        rho_adv[left] -= contrast * a
        rho_adv[right] += contrast * a
        extra = contrast * (q - a)
        face = (
            (vel[:, left] + vel[:, right]) / 2
            if scheme == "centered"
            else np.where(extra >= 0, vel[:, left], vel[:, right])
        )
        divergence[:, left] += extra * face
        divergence[:, right] -= extra * face
    rho_adv = rho_adv.reshape(alpha.shape)
    target = rho_adv * raw - divergence.reshape(raw.shape)
    if scheme != "baseline" and cfg.ratio != 1:
        delta = target / rho_new - raw
        projection = np.einsum("id,d...->i...", C, delta)
        provisional = provisional + 3 * W[:, None, None, None] * projection
    result = np.concatenate((provisional, phase))
    if diagnostics:
        return (
            result,
            hits,
            dict(
                f_post=f,
                rho_adv=rho_adv,
                rho_old=rho_old,
                rho_new=rho_new,
                target=target,
                provisional_moment=raw,
                **(
                    {"pressure_transport_moment": pressure_moment}
                    if link_pressure
                    else {}
                ),
            ),
        )
    return result, hits


def balance(initial, final, details):
    """Independently enumerate every bulk/wall D3Q19 link and both material weights."""
    shape = initial.shape[1:]
    old, adv = details["rho_old"], details["rho_adv"]
    f = details["f_post"]
    grid = np.indices(shape)
    wall, remainder = np.zeros(3), np.zeros(3)
    for i, c in enumerate(C):
        dest = grid + c[::-1, None, None, None]
        ok = np.logical_and.reduce(
            [(dest[d] >= 0) & (dest[d] < shape[d]) for d in range(3)]
        )
        arrived = adv.copy()
        arrived[ok] = adv[tuple(dest[:, ok])]
        wall -= 2 * c * np.sum(old[~ok] * f[i][~ok])
        remainder += c * np.sum(np.where(ok, 1, -1) * f[i] * (arrived - old))
    axes = (1, 2, 3)
    collision = (old * (moment(f) - moment(initial[:19]))).sum(axis=axes)
    observed = (
        details["rho_new"] * moment(final[:19]) - old * moment(initial[:19])
    ).sum(axis=axes)
    pressure = (
        (adv * details["pressure_transport_moment"]).sum(axis=axes)
        if "pressure_transport_moment" in details
        else np.zeros(3)
    )
    return dict(
        pressure_transport=pressure.tolist(),
        wall=wall.tolist(),
        collision=collision.tolist(),
        observed=observed.tolist(),
        advective_residual=remainder.tolist(),
        closure_error=(observed - wall - collision - remainder - pressure).tolist(),
    )
