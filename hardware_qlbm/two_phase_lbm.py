"""Two-distribution D2Q9 phase-field lattice-Boltzmann solver.

This is a low-Mach, periodic, equal-density/equal-viscosity first kinetic
backend for the NSCH model. It uses one pressure distribution and one
Cahn--Hilliard order-parameter distribution. It is classically simulated;
quantum state preparation, signed-population measurement, and circuit streaming
are not implemented here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


CS2 = 1.0 / 3.0
C = np.asarray(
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
W = np.asarray((4.0 / 9.0, *(1.0 / 9.0 for _ in range(4)), *(1.0 / 36.0 for _ in range(4))))


@dataclass(frozen=True)
class LBMParameters:
    density: float = 1.0
    kinematic_viscosity: float = 0.05
    mobility: float = 0.01
    phase_coupling: float = 1.0
    bulk_energy: float = 0.04
    gradient_energy: float = 0.02
    gravity: tuple[float, float] = (0.0, 0.0)
    max_mach: float = 0.2

    def __post_init__(self) -> None:
        positive = (
            self.density,
            self.kinematic_viscosity,
            self.mobility,
            self.phase_coupling,
            self.bulk_energy,
            self.gradient_energy,
            self.max_mach,
        )
        if not np.isfinite(positive).all() or min(positive) <= 0.0:
            raise ValueError("density, transport, free-energy and Mach parameters must be positive")
        if len(self.gravity) != 2 or not np.isfinite(self.gravity).all():
            raise ValueError("gravity must contain two finite components")

    @property
    def tau_flow(self) -> float:
        return 0.5 + self.kinematic_viscosity / CS2

    @property
    def tau_phase(self) -> float:
        return 0.5 + self.mobility / (self.phase_coupling * CS2)


@dataclass(frozen=True)
class LBMState:
    """Hydrodynamic pressure and order-parameter distributions, each (..., 9)."""

    flow: np.ndarray
    phase: np.ndarray
    step: int = 0


@dataclass(frozen=True)
class LBMDiagnostics:
    order_parameter_before: float
    order_parameter_after: float
    mixture_mass: float
    max_speed: float
    max_mach: float
    max_divergence: float
    min_phi: float
    max_phi: float


def _validate_state(state: LBMState) -> tuple[int, int]:
    flow = np.asarray(state.flow, dtype=np.float64)
    phase = np.asarray(state.phase, dtype=np.float64)
    if flow.ndim != 3 or flow.shape[-1] != 9 or phase.shape != flow.shape:
        raise ValueError("flow and phase must both have shape (ny, nx, 9)")
    if min(flow.shape[:2]) < 4:
        raise ValueError("periodic D2Q9 grid must be at least 4x4")
    if not np.isfinite(flow).all() or not np.isfinite(phase).all():
        raise ValueError("populations must be finite")
    if state.step < 0:
        raise ValueError("step must be nonnegative")
    return flow.shape[:2]


def _shift(field: np.ndarray, direction: int, sign: int = 1) -> np.ndarray:
    cx, cy = C[direction].astype(np.int64)
    return np.roll(field, shift=(sign * int(cy), sign * int(cx)), axis=(0, 1))


def gradient(field: np.ndarray) -> np.ndarray:
    """Isotropic D2Q9 gradient in lattice units."""
    a = np.asarray(field, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("gradient expects a scalar 2D field")
    result = np.zeros(a.shape + (2,), dtype=np.float64)
    for i in range(1, 9):
        # A positive stencil neighbor is field(x + c_i); np.roll's positive
        # shift returns field(x - c_i), so gradients use the negative shift.
        result += W[i] * C[i] * _shift(a, i, -1)[..., None] / CS2
    return result


def laplacian(field: np.ndarray) -> np.ndarray:
    """Isotropic D2Q9 Laplacian in lattice units."""
    a = np.asarray(field, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("laplacian expects a scalar 2D field")
    result = np.zeros_like(a)
    for i in range(1, 9):
        result += W[i] * (_shift(a, i, 1) - a)
    return 2.0 * result / CS2


def chemical_potential(phi: np.ndarray, params: LBMParameters) -> np.ndarray:
    return params.bulk_energy * phi * (phi * phi - 1.0) - params.gradient_energy * laplacian(phi)


def _moments(populations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    density = np.sum(populations, axis=-1)
    momentum = np.einsum("...i,id->...d", populations, C)
    return density, momentum


def _pressure_equilibrium(pressure: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    cu = np.einsum("...d,id->...i", velocity, C)
    speed2 = np.sum(velocity * velocity, axis=-1)
    return W * (
        pressure[..., None] / CS2
        + cu / CS2
        + cu * cu / (2.0 * CS2 * CS2)
        - speed2[..., None] / (2.0 * CS2)
    )


def _phase_equilibrium(
    phi: np.ndarray,
    velocity: np.ndarray,
    mu: np.ndarray,
    params: LBMParameters,
) -> np.ndarray:
    cu = np.einsum("...d,id->...i", velocity, C)
    speed2 = np.sum(velocity * velocity, axis=-1)
    result = np.empty(phi.shape + (9,), dtype=np.float64)
    result[..., 0] = (
        phi
        + (W[0] - 1.0) * params.phase_coupling * mu
        - W[0] * phi * speed2 / (2.0 * CS2)
    )
    result[..., 1:] = W[1:] * params.phase_coupling * mu[..., None] + W[1:] * phi[..., None] * (
        cu[..., 1:] / CS2
        + cu[..., 1:] ** 2 / (2.0 * CS2 * CS2)
        - speed2[..., None] / (2.0 * CS2)
    )
    return result


def _phase_source(phi: np.ndarray, acceleration: np.ndarray) -> np.ndarray:
    cu_acceleration = np.einsum("...d,id->...i", acceleration, C)
    return W * phi[..., None] * cu_acceleration / CS2


def _flow_source(
    velocity: np.ndarray,
    force: np.ndarray,
    grad_pressure: np.ndarray,
    density: float,
) -> np.ndarray:
    """Guo-type pressure-distribution source for constant density."""
    force_minus_grad_pressure = force - grad_pressure
    cu = np.einsum("...d,id->...i", velocity, C)
    cu_force = np.einsum("...d,id->...i", force, C)
    cu_residual_force = np.einsum("...d,id->...i", force_minus_grad_pressure, C)
    velocity_residual_force = np.sum(velocity * force_minus_grad_pressure, axis=-1)
    double_contraction = cu * cu_residual_force - CS2 * velocity_residual_force[..., None]
    return W / density * (
        cu_force / CS2 + double_contraction / (CS2 * CS2)
    )


def macros(state: LBMState, params: LBMParameters) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode phase, pressure, velocity, chemical potential, and force density."""
    _validate_state(state)
    phi = np.sum(state.phase, axis=-1)
    if np.min(phi) < -1.0 or np.max(phi) > 1.0:
        raise ValueError("phase populations reconstruct phi outside [-1, 1]")
    pressure = CS2 * np.sum(state.flow, axis=-1)
    mu = chemical_potential(phi, params)
    force = -phi[..., None] * gradient(mu)
    force += params.density * np.asarray(params.gravity, dtype=np.float64)
    _, raw_momentum = _moments(state.flow)
    velocity = raw_momentum + force / (2.0 * params.density)
    return phi, pressure, velocity, mu, force


def initialize(
    phi: np.ndarray,
    velocity: np.ndarray,
    pressure: np.ndarray | float = 0.0,
    params: LBMParameters = LBMParameters(),
) -> LBMState:
    """Initialize both equilibria for prescribed phase, pressure, and velocity."""
    phi = np.asarray(phi, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    pressure_array = np.broadcast_to(np.asarray(pressure, dtype=np.float64), phi.shape).copy()
    if phi.ndim != 2 or min(phi.shape) < 4:
        raise ValueError("phi must be a 2D periodic grid of at least 4x4")
    if velocity.shape != phi.shape + (2,) or not np.isfinite(phi).all() or not np.isfinite(velocity).all():
        raise ValueError("velocity must be finite with shape (ny, nx, 2)")
    if not np.isfinite(pressure_array).all() or np.min(phi) < -1.0 or np.max(phi) > 1.0:
        raise ValueError("pressure must be finite and phi must lie in [-1, 1]")
    speed = np.sqrt(np.sum(velocity * velocity, axis=-1))
    if float(np.max(speed)) / np.sqrt(CS2) > params.max_mach:
        raise ValueError("initial velocity exceeds configured low-Mach domain")
    mu = chemical_potential(phi, params)
    force = -phi[..., None] * gradient(mu)
    force += params.density * np.asarray(params.gravity, dtype=np.float64)
    raw_velocity = velocity - force / (2.0 * params.density)
    flow = _pressure_equilibrium(pressure_array, raw_velocity)
    phase = _phase_equilibrium(phi, velocity, mu, params)
    state = LBMState(flow=flow, phase=phase)
    if not np.isfinite(state.flow).all() or not np.isfinite(state.phase).all():
        raise ValueError("initialization generated non-finite populations")
    return state


def step(
    state: LBMState,
    params: LBMParameters = LBMParameters(),
) -> tuple[LBMState, LBMDiagnostics]:
    """Apply local phase/flow collisions followed by periodic D2Q9 streaming."""
    ny, nx = _validate_state(state)
    phi, pressure, velocity, mu, force = macros(state, params)
    speed = np.sqrt(np.sum(velocity * velocity, axis=-1))
    max_speed = float(np.max(speed))
    max_mach = max_speed / np.sqrt(CS2)
    if max_mach > params.max_mach:
        raise ValueError(f"low-Mach limit exceeded: Ma={max_mach:.6g}")

    grad_pressure = gradient(pressure)
    acceleration = (
        -grad_pressure / params.density
        + params.kinematic_viscosity * np.stack(
            (laplacian(velocity[..., 0]), laplacian(velocity[..., 1])), axis=-1
        )
        + force / params.density
    )
    phase_eq = _phase_equilibrium(phi, velocity, mu, params)
    flow_eq = _pressure_equilibrium(pressure, velocity)
    phase_source = _phase_source(phi, acceleration)
    flow_source = _flow_source(velocity, force, grad_pressure, params.density)

    phase_post = state.phase - (state.phase - phase_eq) / params.tau_phase
    phase_post += (1.0 - 0.5 / params.tau_phase) * phase_source
    flow_post = state.flow - (state.flow - flow_eq) / params.tau_flow
    flow_post += (1.0 - 0.5 / params.tau_flow) * flow_source

    phase_streamed = np.empty_like(phase_post)
    flow_streamed = np.empty_like(flow_post)
    for i in range(9):
        phase_streamed[..., i] = _shift(phase_post[..., i], i, 1)
        flow_streamed[..., i] = _shift(flow_post[..., i], i, 1)

    result = LBMState(flow=flow_streamed, phase=phase_streamed, step=state.step + 1)
    phi_new, _, velocity_new, _, _ = macros(result, params)
    if np.min(phi_new) < -1.0 or np.max(phi_new) > 1.0:
        raise ValueError("phase LBM left [-1, 1]; reduce mobility/timestep or revise parameters")
    max_mach_new = float(np.max(np.sqrt(np.sum(velocity_new * velocity_new, axis=-1)))) / np.sqrt(CS2)
    if max_mach_new > params.max_mach:
        raise ValueError(f"low-Mach limit exceeded after streaming: Ma={max_mach_new:.6g}")
    divergence = gradient(velocity_new[..., 0])[..., 0] + gradient(velocity_new[..., 1])[..., 1]
    phase_before = float(np.sum(phi))
    phase_after = float(np.sum(phi_new))
    if abs(phase_after - phase_before) > 1e-10 * max(1.0, abs(phase_before)):
        raise ArithmeticError("periodic D2Q9 phase streaming failed global conservation")
    diagnostics = LBMDiagnostics(
        order_parameter_before=phase_before,
        order_parameter_after=phase_after,
        mixture_mass=float(params.density * nx * ny),
        max_speed=float(np.max(np.sqrt(np.sum(velocity_new * velocity_new, axis=-1)))),
        max_mach=max_mach_new,
        max_divergence=float(np.max(np.abs(divergence))),
        min_phi=float(np.min(phi_new)),
        max_phi=float(np.max(phi_new)),
    )
    return result, diagnostics
