"""Classical reference components for a candidate two-phase D2Q9 model.

This module validates local collision/drag algebra and a free-energy closure
primitive. It does not contain a spatial dam-break solver or a quantum
implementation of these operations.
"""
from __future__ import annotations

import numpy as np


CS2 = 1.0 / 3.0
C = np.array(
    (
        (0.0, 0.0),
        (-1.0, 0.0),
        (0.0, -1.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (-1.0, -1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (1.0, 1.0),
    ),
    dtype=np.float64,
)
W = np.array((4.0 / 9.0, *(1.0 / 9.0 for _ in range(4)), *(1.0 / 36.0 for _ in range(4))))


def equilibrium(rho: np.ndarray | float, velocity: np.ndarray) -> np.ndarray:
    """D2Q9 second-order isothermal equilibrium in lattice units."""
    rho = np.asarray(rho, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    cu = np.einsum("...d,id->...i", velocity, C)
    u2 = np.sum(velocity * velocity, axis=-1)
    return rho[..., None] * W * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2[..., None])


def moments(populations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return phase density and momentum for arrays shaped (..., 9, 2)."""
    f = np.asarray(populations, dtype=np.float64)
    if f.ndim < 2 or f.shape[-2:] != (9, 2):
        raise ValueError("populations must have shape (..., 9, 2)")
    rho = f.sum(axis=-2)
    momentum = np.einsum("...ip,id->...pd", f, C)
    # The contraction above gives (..., phase, component).
    return rho, momentum


def phase_fractions(
    phase_density: np.ndarray, reference_density: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return mass fraction and volume fraction of liquid, respectively."""
    rho = np.asarray(phase_density, dtype=np.float64)
    rho0 = np.asarray(reference_density, dtype=np.float64)
    if rho.shape[-1] != 2 or rho0.shape != (2,) or np.any(rho < 0.0) or np.any(rho0 <= 0.0):
        raise ValueError("two nonnegative phase densities and positive references are required")
    total = rho.sum(axis=-1)
    liquid_mass = np.divide(rho[..., 0], total, out=np.zeros_like(total), where=total > 0.0)
    occupied_volume = rho / rho0
    volume_sum = occupied_volume.sum(axis=-1)
    liquid_volume = np.divide(
        occupied_volume[..., 0], volume_sum, out=np.zeros_like(total), where=volume_sum > 0.0
    )
    return liquid_mass, liquid_volume


def viscosity(omega: tuple[float, float]) -> np.ndarray:
    """BGK kinematic viscosities for dt=dx=1, with 0 < omega <= 1."""
    relaxation = np.asarray(omega, dtype=np.float64)
    if relaxation.shape != (2,) or not np.all((relaxation > 0.0) & (relaxation <= 1.0)):
        raise ValueError("convex, positivity-compatible relaxation requires 0 < omega <= 1")
    return CS2 * (1.0 / relaxation - 0.5)


def mixture_pressure(phase_density: np.ndarray) -> np.ndarray:
    """Isothermal ideal-mixture baseline pressure, p=cs^2*(rho_l+rho_g)."""
    rho = np.asarray(phase_density, dtype=np.float64)
    if rho.shape[-1] != 2 or np.any(rho < 0.0):
        raise ValueError("phase_density must end in two nonnegative components")
    return CS2 * rho.sum(axis=-1)


def free_energy_pressure_tensor(
    volume_fraction: np.ndarray,
    total_density: np.ndarray | float,
    bulk_strength: float,
    gradient_strength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Periodic square-gradient chemical potential and thermodynamic stress.

    The bulk free-energy density is ``A/4 * alpha^2 * (1-alpha)^2`` and the
    gradient term is ``kappa/2 * |grad(alpha)|^2``. The pressure tensor adds
    the ideal mixture pressure and the corresponding Korteweg stress. This is
    a candidate closure; parameter calibration and a stable forced solver are
    deliberately outside this module.
    """
    alpha = np.asarray(volume_fraction, dtype=np.float64)
    rho = np.asarray(total_density, dtype=np.float64)
    if alpha.ndim != 2 or np.any(alpha < 0.0) or np.any(alpha > 1.0):
        raise ValueError("volume_fraction must be a 2D field in [0,1]")
    if rho.shape not in ((), alpha.shape) or np.any(rho < 0.0):
        raise ValueError("total_density must be nonnegative and scalar or match the field")
    if not np.isfinite((bulk_strength, gradient_strength)).all() or bulk_strength <= 0 or gradient_strength <= 0:
        raise ValueError("free-energy parameters must be finite and positive")

    left = np.roll(alpha, 1, axis=1)
    right = np.roll(alpha, -1, axis=1)
    up = np.roll(alpha, 1, axis=0)
    down = np.roll(alpha, -1, axis=0)
    grad_x = 0.5 * (right - left)
    grad_y = 0.5 * (down - up)
    laplacian = left + right + up + down - 4.0 * alpha

    bulk_energy = (bulk_strength / 4.0) * alpha * alpha * (1.0 - alpha) ** 2
    bulk_mu = (bulk_strength / 2.0) * alpha * (1.0 - alpha) * (1.0 - 2.0 * alpha)
    chemical_potential = bulk_mu - gradient_strength * laplacian
    grad_sq = grad_x * grad_x + grad_y * grad_y
    scalar = CS2 * rho + alpha * chemical_potential - bulk_energy - 0.5 * gradient_strength * grad_sq
    stress = np.empty(alpha.shape + (2, 2), dtype=np.float64)
    stress[..., 0, 0] = scalar + gradient_strength * grad_x * grad_x
    stress[..., 1, 1] = scalar + gradient_strength * grad_y * grad_y
    stress[..., 0, 1] = gradient_strength * grad_x * grad_y
    stress[..., 1, 0] = stress[..., 0, 1]
    return chemical_potential, stress, np.stack((grad_x, grad_y), axis=-1)


def collide_local(
    populations: np.ndarray,
    omega: tuple[float, float] = (0.7, 0.8),
    drag: float = 0.0,
) -> np.ndarray:
    """Apply conservative interphase drag, then phase-specific local BGK.

    Input shape is ``(..., 9, 2)``. Drag impulse on liquid is
    ``drag * rho_l*rho_g/rho * (u_g-u_l)`` and the gas receives its negative.
    The distribution correction uses ``w_i (c_i . impulse)/cs^2``, which
    changes momentum by the impulse and leaves each phase mass unchanged.
    Nonpositive equilibria/targets are rejected; there is no clipping.
    """
    f = np.asarray(populations, dtype=np.float64)
    if f.ndim < 2 or f.shape[-2:] != (9, 2) or not np.isfinite(f).all() or np.any(f < 0.0):
        raise ValueError("finite nonnegative D2Q9 two-phase populations are required")
    omega_array = np.asarray(omega, dtype=np.float64)
    if omega_array.shape != (2,) or not np.all((omega_array > 0.0) & (omega_array <= 1.0)):
        raise ValueError("convex, positivity-compatible relaxation requires 0 < omega <= 1")
    if not np.isfinite(drag) or not 0.0 <= drag <= 1.0:
        raise ValueError("drag must be in [0,1]")

    rho, momentum = moments(f)
    total = rho.sum(axis=-1)
    velocities = np.divide(
        momentum,
        rho[..., :, None],
        out=np.zeros_like(momentum),
        where=rho[..., :, None] > 0.0,
    )
    reduced_mass = np.divide(
        rho[..., 0] * rho[..., 1], total,
        out=np.zeros_like(total), where=total > 0.0,
    )
    impulse_liquid = drag * reduced_mass[..., None] * (velocities[..., 1, :] - velocities[..., 0, :])
    impulses = np.stack((impulse_liquid, -impulse_liquid), axis=-2)
    correction = np.einsum("...pd,id->...ip", impulses, C) * W[:, None] / CS2
    dragged = f + correction
    if np.min(dragged) < -1e-13:
        raise ValueError("drag impulse would create a negative population")
    if np.min(dragged) < 0.0:
        raise ValueError("drag impulse is outside the strict nonnegative support")

    dragged_rho, dragged_momentum = moments(dragged)
    post_velocity = np.divide(
        dragged_momentum,
        dragged_rho[..., :, None],
        out=np.zeros_like(dragged_momentum),
        where=dragged_rho[..., :, None] > 0.0,
    )
    eq = np.swapaxes(equilibrium(dragged_rho, post_velocity), -1, -2)
    if np.min(eq) < -1e-13:
        raise ValueError("D2Q9 equilibrium is negative outside the supported velocity domain")
    result = (1.0 - omega_array) * dragged + omega_array * eq
    if np.min(result) < -1e-13:
        raise ValueError("BGK target is negative outside the supported regime")
    if np.min(result) < 0.0:
        raise ValueError("BGK result is outside strict nonnegative support")
    return result


def scalar_reference(
    populations: np.ndarray,
    omega: tuple[float, float],
    drag: float,
) -> np.ndarray:
    """Independent cell/phase/direction scalar reference for local collision."""
    f = np.asarray(populations, dtype=np.float64)
    if f.ndim != 4 or f.shape[-2:] != (9, 2):
        raise ValueError("scalar reference expects shape (ny,nx,9,2)")
    ny, nx = f.shape[:2]
    out = np.empty_like(f)
    for y in range(ny):
        for x in range(nx):
            density = [0.0, 0.0]
            momentum = [[0.0, 0.0], [0.0, 0.0]]
            for phase in range(2):
                for direction in range(9):
                    value = float(f[y, x, direction, phase])
                    density[phase] += value
                    momentum[phase][0] += value * float(C[direction, 0])
                    momentum[phase][1] += value * float(C[direction, 1])
            total = density[0] + density[1]
            velocity = [
                [momentum[p][d] / density[p] if density[p] else 0.0 for d in range(2)]
                for p in range(2)
            ]
            reduced_mass = density[0] * density[1] / total if total else 0.0
            impulse = [
                drag * reduced_mass * (velocity[1][d] - velocity[0][d])
                for d in range(2)
            ]
            for phase in range(2):
                delta = impulse if phase == 0 else [-value for value in impulse]
                dragged = []
                for direction in range(9):
                    dot = delta[0] * float(C[direction, 0]) + delta[1] * float(C[direction, 1])
                    dragged.append(
                        float(f[y, x, direction, phase])
                        + float(W[direction]) * dot / CS2
                    )
                phase_momentum = [
                    sum(dragged[i] * float(C[i, d]) for i in range(9)) for d in range(2)
                ]
                post_u = [phase_momentum[d] / density[phase] if density[phase] else 0.0 for d in range(2)]
                u2 = post_u[0] * post_u[0] + post_u[1] * post_u[1]
                for direction in range(9):
                    cu = float(C[direction, 0]) * post_u[0] + float(C[direction, 1]) * post_u[1]
                    equilibrium_value = density[phase] * float(W[direction]) * (
                        1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2
                    )
                    out[y, x, direction, phase] = dragged[direction] + float(omega[phase]) * (
                        equilibrium_value - dragged[direction]
                    )
    return out
