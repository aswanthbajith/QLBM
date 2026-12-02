"""Register-connected M28 two-phase dynamics with M35-M37 interface operators."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import gcd, lcm

import numpy as np

from qlbm.multiphase.kernels.equilibrium import Equilibrium
from qlbm.multiphase.kernels.force import Force
from qlbm.multiphase.kernels.moments import JointMacros
from qlbm.multiphase.kernels.normal import ConnectedInterface
from qlbm.multiphase.kernels.polynomial import InterfacePolynomial
from qlbm.multiphase.kernels.stencil import Stencil
from qlbm.multiphase.lattice import C7, C19, M19

from .gates import boolean_or, divide, product
from .network import Route, Tape


@dataclass(frozen=True)
class Physics:
    ratio: float = 998 / 1.2
    mu_ratio: float = 0.001 / 0.000018
    nu_liquid: float = 0.00125
    sigma: float = 2.5e-6
    xi: float = 3.0
    tau_phase: float = 0.725
    gravity: float = 6.25e-5

    @classmethod
    def primary_validation(cls):
        """Frozen minimal two-phase benchmark physics.

        This preset keeps a moderate 4:1 density contrast and constant dynamic
        viscosity while disabling surface tension. Defaults remain unchanged
        for compatibility with historical experiments.
        """
        return cls(
            ratio=4.0,
            mu_ratio=1.0,
            nu_liquid=0.01,
            sigma=0.0,
            xi=3.0,
            tau_phase=0.725,
            gravity=6.25e-5,
        )

    def check(self, k):
        if not np.isfinite(list(vars(self).values())).all():
            raise ValueError("finite material and solver parameters required")
        if not (
            1 <= self.ratio
            and 0 < self.mu_ratio
            and 0 < self.nu_liquid < 1
            and 0 <= self.sigma < 1
            and 1 <= self.xi <= 8
            and self.tau_phase > 0.5
            and abs(self.gravity) < 1
        ):
            raise ValueError("parameters outside solver domain")
        if (
            min(
                round((1 << k) / self.ratio),
                round((1 << k) * self.nu_liquid / self.mu_ratio),
            )
            < 1
        ):
            raise ValueError("light phase rounds to zero at selected precision")


@lru_cache(maxsize=8)
def kernels(k, config):
    return (
        JointMacros(k, config.ratio, config.mu_ratio, config.nu_liquid),
        Stencil(k) if config.sigma else None,
        Stencil(k, False),
        InterfacePolynomial(k, config.xi, compact=None, lap_den=6)
        if config.sigma
        else None,
        ConnectedInterface(k),
        Force(k, config.gravity),
        Force(k),
        Equilibrium(k),
        Equilibrium(k, phase=True),
    )


def dot(t, coefficients, words):
    return t.lin(*((int(a), x) for a, x in zip(coefficients, words, strict=True) if a))


def samples(t, x):
    return [t.neighbour(x, c) for c in C19]


@lru_cache(maxsize=1)
def projection_rows():
    """Integer orthogonal representatives of the ten M28 low-order modes."""
    x, y, z = C19.T
    candidates = [
        np.ones(19, int),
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
    rows = []
    for candidate in candidates:
        v = [Fraction(int(c)) for c in candidate]
        for row in rows:
            coeff = sum(a * int(b) for a, b in zip(v, row)) / int(row @ row)
            v = [a - coeff * int(b) for a, b in zip(v, row)]
        denominator = lcm(*(a.denominator for a in v))
        row = np.array([int(a * denominator) for a in v])
        row //= gcd(*map(int, row))
        rows.append(row)
    rows = np.array(rows)
    np.testing.assert_allclose(
        rows / np.linalg.norm(rows, axis=1)[:, None], M19[:10], atol=1e-13
    )
    return rows


def forces(
    t,
    cfg,
    blocks,
    f,
    h,
    *,
    share_faces=False,
    link_pressure=False,
    capillary_force="cell",
):
    macros, stencil, grad_only, poly, source, predictor, corrector, _, _ = blocks
    t.stage = "moments and material coupling"
    alpha, pressure, jx, jy, jz, rho, mu = t.call(macros, *f, *h)
    nu = t.div(mu, rho)
    shear_rate = t.div(t.scale(rho, 2), t.lin((1, rho), (6, mu)))

    around = samples(t, alpha)
    if cfg.sigma == 0:
        # Keep the interface stencil needed by the phase source, but omit the
        # inactive gradient/Laplacian and chemical-potential force arithmetic.
        t.stage = "surface tension disabled"
        capillary = [t.constant(0)] * 3
    else:
        t.stage = "phase stencil and capillary force"
        gx, gy, gz, lap_num = t.call(stencil, *around)
        _, _, chem_num = t.call(poly, alpha, lap_num)
        chemical_potential = t.scale(chem_num, cfg.sigma / poly.den)
        if capillary_force == "paired_face":
            from .capillary import paired_face_acceleration

            capillary = paired_face_acceleration(
                t, alpha, chemical_potential, rho
            )
        else:
            chem_over_rho = t.div(chemical_potential, rho)
            capillary = [
                t.mul(chem_over_rho, t.scale(g, Fraction(1, 12)))
                for g in (gx, gy, gz)
            ]

    t.stage = "face pressure and relative density gradient"
    if share_faces:
        from .shared_faces import pressure_faces

        contrast, weighted_pressure = pressure_faces(t, C19[1:], rho, pressure)
    else:
        contrast, weighted_pressure = [], []
        for c in C19[1:]:
            other = t.neighbour(rho, c)
            q = t.div(t.sub(other, rho), t.add(other, rho))
            contrast.append(q)
            weighted_pressure.append(
                t.mul(q, t.add(pressure, t.neighbour(pressure, c)))
            )
    stencil_weights = np.where(np.count_nonzero(C19[1:], axis=1) == 1, 2, 1)
    relative, base = [], []
    for axis in range(3):
        coefficients = stencil_weights * C19[1:, axis]
        relative.append(t.scale(dot(t, coefficients, contrast), Fraction(1, 6)))
        if link_pressure:
            base.append(capillary[axis])
        else:
            face = t.scale(dot(t, coefficients, weighted_pressure), Fraction(-1, 36))
            base.append(t.add(face, capillary[axis]))

    t.stage = "velocity predictor and viscous stress"
    j = (jx, jy, jz)
    pred = t.call(predictor, *j, *base)
    gradients = []
    for twice_velocity in pred[3:]:
        u_pred = t.scale(twice_velocity, Fraction(1, 2))
        nums = t.call(grad_only, *samples(t, u_pred))
        gradients.append([t.scale(v, Fraction(1, 12)) for v in nums])
    viscous = []
    for i in range(3):
        contraction = t.add(
            *(
                t.mul(t.add(gradients[i][d], gradients[d][i]), relative[d])
                for d in range(3)
            )
        )
        viscous.append(t.mul(nu, contraction))
    # Handles into existing wires for offline physical diagnostics. No extra gates.
    t.capillary_acceleration = tuple(capillary)
    t.viscous_acceleration = tuple(viscous)
    corrected = t.call(corrector, *j, *pred[:3], *viscous)
    velocity = [t.scale(v, Fraction(1, 2)) for v in corrected[3:6]]
    hydro_source = [t.scale(v, Fraction(1, 12)) for v in corrected[6:]]

    t.stage = "interface normal and directional phase source"
    connected = t.call(source, *around)
    phase_source = [t.constant(0)]
    for axis in range(3):
        pos = t.scale(connected[3 + 2 * axis], 1 / (2 * cfg.xi))
        phase_source.extend((pos, t.scale(pos, -1)))
    return (
        alpha,
        pressure,
        velocity,
        shear_rate,
        hydro_source,
        phase_source,
        rho,
        weighted_pressure,
    )


def collide_hydro(t, f, eq, src, rate):
    """Apply MRT using its orthogonal projections, retaining variable shear rate."""
    d = [
        t.lin((1, e), (-1, v), (-1, t.scale(s, Fraction(1, 2))))
        for e, v, s in zip(eq, f, src)
    ]
    rows = projection_rows()
    high = Fraction(6, 5)
    shear_adjust = t.sub(rate, t.constant(round(high * t.S)))
    adjusted = []
    for i, row in enumerate(rows):
        norm_squared = int(row @ row)
        moment = dot(t, row, d)
        if i < 5:
            coeff = (-high if i < 4 else 1 - high) / norm_squared
            adjusted.append(t.scale(moment, coeff))
        else:
            adjusted.append(
                t.mul(t.scale(moment, Fraction(1, norm_squared)), shear_adjust)
            )
    return [
        t.add(v, s, t.scale(delta, high), dot(t, column, adjusted))
        for v, s, delta, column in zip(f, src, d, rows.T, strict=True)
    ]


def collide_phase(t, h, alpha, eq, src, tau):
    """All six nonconserved modes have the same rate; rest enforces the zeroth moment."""
    omega = 1 / Fraction(str(tau))
    moving = [
        t.add(v, t.scale(t.sub(e, v), omega), t.scale(s, 1 - omega / 2))
        for v, e, s in zip(h[1:], eq[1:], src[1:], strict=True)
    ]
    return [t.sub(alpha, t.add(*moving)), *moving]


def flux_limiter(t, h, alpha, *, strict=False):
    """M20 face FCT in h variables, including the global no-correction branch."""
    zero, one = t.constant(0), t.constant(t.S)
    faces = []
    for i in (1, 3, 5):
        c = C7[i]
        neighbor = t.neighbour(h[i + 1], c)
        hi = t.sub(h[i], neighbor)
        valid = ((t.positions + c[::-1] >= 0) & (t.positions + c[::-1] < t.shape)).all(
            axis=1
        )
        hi = t.route(hi, np.where(valid, np.arange(t.n), -1).astype(np.int32))
        difference = t.sub(alpha, t.neighbour(alpha, c))
        if strict:
            # Truncate signed diffusion toward zero. The six total gains and
            # losses fit the available capacity. A signed one-bit word is -1 or 0.
            biased = t.lin((1, difference), (-7, difference[-1:]))
            lo = t.fit(biased[3:], t.width)
        else:
            lo = t.scale(difference, Fraction(1, 8))
        faces.append((c, hi, lo, t.sub(hi, lo)))

    def incoming(x, c):
        return t.neighbour(x, -c, padding="zero")

    def divergence(column):
        return t.add(
            alpha, *(t.sub(incoming(row[column], row[0]), row[column]) for row in faces)
        )

    high, low = divergence(1), divergence(2)
    tol = 0 if strict else int(Fraction(1, 10**14) * t.S)
    outside = t.call(
        boolean_or(), t.lt(high, t.constant(-tol)), t.lt(t.constant(t.S + tol), high)
    )[0]
    active = t.any_site(outside)
    plus, minus = [], []
    for c, _, _, d in faces:
        inc = t.maximum(d, zero)
        dec = t.maximum(t.scale(d, -1), zero)
        plus.extend((dec, incoming(inc, c)))
        minus.extend((inc, incoming(dec, c)))

    def budget(capacity, demand):
        cap = t.maximum(capacity, zero)
        # Keep the quotient in [0,1] even for a one-tick demand.
        q = t.call(
            divide(t.width, t.k, truncate=strict),
            t.minimum(cap, demand),
            t.maximum(demand, t.constant(1)),
        )[0]
        return t.where(t.lt(cap, demand), q, one)

    rp = budget(t.sub(one, low), t.add(*plus))
    rm = budget(low, t.add(*minus))
    out = list(h)
    rest = h[0]
    for i, (c, _, _, d) in enumerate(faces):
        forward = t.minimum(rm, t.neighbour(rp, c))
        reverse = t.minimum(rp, t.neighbour(rm, c))
        negative = t.lt(d, zero)
        factor = t.where(negative, reverse, forward)
        if strict:
            magnitude = t.where(negative, t.scale(d, -1), d)
            allowed = t.call(
                product(t.width, t.k, compact=t.compact_arithmetic, floor=True),
                factor,
                magnitude,
            )[0]
            change = t.sub(t.where(negative, t.scale(allowed, -1), allowed), d)
            change = t.where(active, change, zero)
            correction = t.scale(change, Fraction(1, 2))
            # Preserve the full face flux on odd ticks.
            inc = incoming(t.sub(change, correction), c)
        else:
            half_change = t.scale(t.sub(t.mul(factor, d), d), Fraction(1, 2))
            correction = t.where(active, half_change, zero)
            inc = incoming(correction, c)
        out[1 + 2 * i] = t.add(h[1 + 2 * i], correction)
        out[2 + 2 * i] = t.sub(h[2 + 2 * i], inc)
        rest = t.lin((1, rest), (-1, correction), (1, inc))
    out[0] = rest
    return out, active


def build(
    shape=(4, 4, 4),
    config=Physics(),
    k=48,
    background_offset=None,
    *,
    share_faces=False,
    recycle_workspace=False,
    phase_momentum="baseline",
    compact_arithmetic=False,
    pressure_transport="original",
    capillary_force="cell",
):
    """Compile for a fixed closed lattice. Geometry and physical constants are public.

    Optional background_offset is P^{-1}(f_background) - collision_background
    in population units, supplied once when compiling a hydrostatically balanced run.
    capillary_force selects the established cell-centered force or the
    experimental reversible paired-face force.
    """
    if phase_momentum not in ("baseline", "centered", "donor"):
        raise ValueError("unknown phase momentum scheme")
    if pressure_transport not in ("original", "balanced"):
        raise ValueError("unknown pressure transport")
    if capillary_force not in ("cell", "paired_face"):
        raise ValueError("unknown capillary force scheme")
    link_pressure = pressure_transport == "balanced" and config.ratio != 1
    t = Tape(shape, k, compact_arithmetic=compact_arithmetic)
    t.phase_momentum = phase_momentum
    t.pressure_transport = pressure_transport
    t.capillary_force = capillary_force
    shape, k = t.shape, t.k
    config.check(k)
    blocks = kernels(k, config)
    f, h = t.inputs[:19], t.inputs[19:]
    alpha, pressure, u, rate, sf, sh, rho, weighted = forces(
        t,
        config,
        blocks,
        f,
        h,
        share_faces=share_faces,
        link_pressure=link_pressure,
        capillary_force=capillary_force,
    )
    t.stage = "D3Q19 equilibrium and MRT collision"
    eq = [t.scale(v, Fraction(1, 72)) for v in t.call(blocks[-2], pressure, *u)]
    ff = collide_hydro(t, f, eq, sf, rate)
    if background_offset is not None:
        offset = np.asarray(background_offset)
        if (
            offset.shape != (19, *shape)
            or not np.isfinite(offset).all()
            or np.max(abs(offset)) >= 1
        ):
            raise ValueError("invalid hydrostatic offset")
        ff = [
            t.add(v, t.constant(np.rint(d * t.S).astype(np.int64)))
            for v, d in zip(ff, offset)
        ]
    t.stage = "D3Q7 equilibrium and phase collision"
    eq_h = [t.scale(v, Fraction(1, 8)) for v in t.call(blocks[-1], alpha, *u)]
    hh = collide_phase(t, h, alpha, eq_h, sh, config.tau_phase)
    t.stage = "bounded conservative transport"
    hh, active = flux_limiter(t, hh, alpha, strict=pressure_transport == "balanced")
    t.limiter_flag = active
    arrival = new_rho = None
    if link_pressure:
        from .phase_momentum import pressure_arrival

        arrival, new_rho = pressure_arrival(t, config, hh, pressure, rho, weighted)
    if phase_momentum != "baseline" and config.ratio != 1:
        from .phase_momentum import couple

        ff = couple(
            t, config, ff, hh, alpha, u, phase_momentum, arrival=arrival, rho=new_rho
        )
    elif arrival is not None:
        from .phase_momentum import _propagate

        incoming = _propagate(t, arrival, inverse=True)
        ff = [t.add(v, d) for v, d in zip(ff, incoming, strict=True)]
    for src, dst in zip(ff + hh, t.outputs, strict=True):
        t.post.append(
            Route(np.asarray(t.fit(src, t.pw), np.int32), np.asarray(dst, np.int32))
        )
    if recycle_workspace:
        from .workspace import recycle_routes

        return recycle_routes(t)
    return t
