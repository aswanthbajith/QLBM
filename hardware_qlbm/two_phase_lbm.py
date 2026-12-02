"""Two-distribution D2Q9 phase-field lattice-Boltzmann solver.

This is a low-Mach, periodic, variable-density/viscosity BGK kinetic backend
for the NSCH model. It uses one pressure distribution and one Cahn--Hilliard
order-parameter distribution. High-density-ratio stability has not been
established. It is classically simulated; quantum state preparation,
signed-population measurement, and circuit streaming are not implemented here.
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
    rho_liquid: float = 1.0
    rho_gas: float = 1.0
    dynamic_viscosity_liquid: float = 0.05
    dynamic_viscosity_gas: float = 0.05
    mobility: float = 0.01
    phase_coupling: float = 1.0
    bulk_energy: float = 0.04
    gradient_energy: float = 0.02
    gravity: tuple[float, float] = (0.0, 0.0)
    max_mach: float = 0.2
    force_tolerance: float = 1e-12
    force_max_iterations: int = 100

    def __post_init__(self) -> None:
        positive = (
            self.rho_liquid,
            self.rho_gas,
            self.dynamic_viscosity_liquid,
            self.dynamic_viscosity_gas,
            self.mobility,
            self.phase_coupling,
            self.bulk_energy,
            self.gradient_energy,
            self.max_mach,
            self.force_tolerance,
        )
        if not np.isfinite(positive).all() or min(positive) <= 0.0:
            raise ValueError("density, transport, free-energy and Mach parameters must be positive")
        if len(self.gravity) != 2 or not np.isfinite(self.gravity).all():
            raise ValueError("gravity must contain two finite components")
        if self.force_max_iterations < 1:
            raise ValueError("force_max_iterations must be positive")

    def density(self, phi: np.ndarray) -> np.ndarray:
        return 0.5 * (self.rho_liquid * (1.0 + phi) + self.rho_gas * (1.0 - phi))

    def dynamic_viscosity(self, phi: np.ndarray) -> np.ndarray:
        return 0.5 * (
            self.dynamic_viscosity_liquid * (1.0 + phi)
            + self.dynamic_viscosity_gas * (1.0 - phi)
        )

    def kinematic_viscosity(self, phi: np.ndarray) -> np.ndarray:
        return self.dynamic_viscosity(phi) / self.density(phi)

    @property
    def tau_phase(self) -> float:
        return 0.5 + self.mobility / (self.phase_coupling * CS2)

    def tau_flow(self, phi: np.ndarray) -> np.ndarray:
        return 0.5 + self.kinematic_viscosity(phi) / CS2


@dataclass(frozen=True)
class LBMState:
    """Hydrodynamic pressure and order-parameter distributions, each (..., 9)."""

    flow: np.ndarray
    phase: np.ndarray
    step: int = 0


@dataclass(frozen=True)
class LBMDiagnostics:
    """One-step conservation and stability measurements in lattice units.

    ``physical_momentum_*`` is the domain sum of ``rho * u``. The momentum
    residual subtracts only the integrated external gravity impulse. It is a
    whole-step budget discrepancy; by itself it does not identify a net force
    term or isolate its source.
    """

    order_parameter_before: float
    order_parameter_after: float
    mixture_mass_before: float
    mixture_mass_after: float
    physical_momentum_before: tuple[float, float]
    physical_momentum_after: tuple[float, float]
    body_force_impulse: tuple[float, float]
    momentum_balance_residual: tuple[float, float]
    max_speed: float
    max_mach: float
    max_divergence: float
    min_phi: float
    max_phi: float


@dataclass(frozen=True)
class CapillaryPressureDiagnostics:
    max_capillary_force: float
    max_unbalanced_force: float
    max_unbalanced_force_divergence: float
    pressure_mean: float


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


def _velocity_gradient(velocity: np.ndarray) -> np.ndarray:
    result = np.empty(velocity.shape[:2] + (2, 2), dtype=np.float64)
    for component in range(2):
        result[..., component, :] = gradient(velocity[..., component])
    return result


def _divergence_tensor(tensor: np.ndarray) -> np.ndarray:
    result = np.empty(tensor.shape[:2] + (2,), dtype=np.float64)
    for component in range(2):
        result[..., component] = (
            gradient(tensor[..., component, 0])[..., 0]
            + gradient(tensor[..., component, 1])[..., 1]
        )
    return result


def chemical_potential(phi: np.ndarray, params: LBMParameters) -> np.ndarray:
    return params.bulk_energy * phi * (phi * phi - 1.0) - params.gradient_energy * laplacian(phi)


def physical_pressure(
    phi: np.ndarray,
    transformed_pressure: np.ndarray,
    params: LBMParameters,
) -> np.ndarray:
    """Recover hydrodynamic pressure from the LBM transformed pressure.

    The pressure distribution stores ``p = (p_h + kappa*|grad(phi)|^2)/rho``.
    This helper returns ``p_h`` for physical pressure-jump diagnostics.
    """
    order_parameter = np.asarray(phi, dtype=np.float64)
    pressure = np.asarray(transformed_pressure, dtype=np.float64)
    if order_parameter.ndim != 2 or pressure.shape != order_parameter.shape:
        raise ValueError("phi and transformed pressure must be matching 2D fields")
    if (
        not np.isfinite(order_parameter).all()
        or not np.isfinite(pressure).all()
        or np.min(order_parameter) < -1.0
        or np.max(order_parameter) > 1.0
    ):
        raise ValueError("phi and transformed pressure must be finite and phi in [-1, 1]")
    grad_phi = gradient(order_parameter)
    capillary_pressure = params.gradient_energy * np.sum(grad_phi * grad_phi, axis=-1)
    return params.density(order_parameter) * pressure - capillary_pressure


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
    density: np.ndarray | float,
) -> np.ndarray:
    """Guo-type pressure-distribution source for local mixture density."""
    force_minus_grad_pressure = force - grad_pressure
    cu = np.einsum("...d,id->...i", velocity, C)
    cu_force = np.einsum("...d,id->...i", force, C)
    cu_residual_force = np.einsum("...d,id->...i", force_minus_grad_pressure, C)
    velocity_residual_force = np.sum(velocity * force_minus_grad_pressure, axis=-1)
    double_contraction = cu * cu_residual_force - CS2 * velocity_residual_force[..., None]
    inverse_density = 1.0 / np.asarray(density, dtype=np.float64)
    return W * inverse_density[..., None] * (
        cu_force / CS2 + double_contraction / (CS2 * CS2)
    )


def _hydrodynamic_force(
    phi: np.ndarray,
    pressure: np.ndarray,
    velocity: np.ndarray,
    mu: np.ndarray,
    params: LBMParameters,
) -> np.ndarray:
    """Variable-density force corrections for the incompressible phase-field LBM."""
    density = params.density(phi)
    viscosity = params.dynamic_viscosity(phi)
    nu = viscosity / density
    grad_density = gradient(density)
    grad_phi = gradient(phi)
    grad_mu = gradient(mu)
    grad_velocity = _velocity_gradient(velocity)
    strain_twice = grad_velocity + np.swapaxes(grad_velocity, -1, -2)

    capillary_stress = (
        np.sum(grad_phi * grad_phi, axis=-1)[..., None, None] * np.eye(2)
        - grad_phi[..., :, None] * grad_phi[..., None, :]
    )
    capillary_force = params.gradient_energy * _divergence_tensor(capillary_stress)
    pressure_density_force = -pressure[..., None] * grad_density
    viscous_density_force = nu[..., None] * np.einsum(
        "...ij,...j->...i", strain_twice, grad_density
    )
    density_slope = 0.5 * (params.rho_liquid - params.rho_gas)
    diffusive_mass_flux = density_slope * params.mobility * grad_mu
    diffusion_momentum_force = np.einsum(
        "...j,...ij->...i", diffusive_mass_flux, grad_velocity
    )
    body_force = density[..., None] * np.asarray(params.gravity, dtype=np.float64)
    return (
        pressure_density_force
        + capillary_force
        + viscous_density_force
        + diffusion_momentum_force
        + body_force
    )


def capillary_pressure_balance(
    phi: np.ndarray,
    params: LBMParameters,
) -> tuple[np.ndarray, CapillaryPressureDiagnostics]:
    """Find a periodic pressure that balances resolvable capillary force.

    For zero velocity and zero body acceleration, the continuum equilibrium
    implied by this module's pressure-density force is
    ``grad(rho * p) = F_capillary``. The helper solves that periodic scalar
    potential problem in least squares with the exact Fourier symbol of this
    module's D2Q9 gradient stencil, then returns ``p = potential / rho``.
    Checkerboard/Nyquist null modes and the discrete product-rule residual are
    left in the reported force residual. This is an initialization aid; it does
    not change the evolution equations or claim every curved interface is an
    exact discrete equilibrium.
    """
    order_parameter = np.asarray(phi, dtype=np.float64)
    if order_parameter.ndim != 2 or min(order_parameter.shape) < 4:
        raise ValueError("phi must be a two-dimensional periodic grid of at least 4x4")
    if not np.isfinite(order_parameter).all() or np.min(order_parameter) < -1.0 or np.max(order_parameter) > 1.0:
        raise ValueError("phi must be finite and lie in [-1, 1]")
    if not np.allclose(params.gravity, (0.0, 0.0), rtol=0.0, atol=1e-14):
        raise ValueError("periodic capillary pressure balance requires zero body acceleration")

    zeros = np.zeros(order_parameter.shape + (2,), dtype=np.float64)
    mu = chemical_potential(order_parameter, params)
    force = _hydrodynamic_force(
        order_parameter,
        np.zeros_like(order_parameter),
        zeros,
        mu,
        params,
    )
    ny, nx = order_parameter.shape
    kx_values = 2.0 * np.pi * np.fft.fftfreq(nx)
    ky_values = 2.0 * np.pi * np.fft.fftfreq(ny)
    kx, ky = np.meshgrid(kx_values, ky_values)
    symbol_x = np.zeros(order_parameter.shape, dtype=np.float64)
    symbol_y = np.zeros(order_parameter.shape, dtype=np.float64)
    for direction in range(1, 9):
        phase = kx * C[direction, 0] + ky * C[direction, 1]
        symbol_x += W[direction] * C[direction, 0] * np.sin(phase) / CS2
        symbol_y += W[direction] * C[direction, 1] * np.sin(phase) / CS2
    # These are exact nulls of the integer-lattice central-gradient stencil;
    # floating sin(pi) residuals must not become huge pressure modes.
    symbol_x[np.abs(symbol_x) < 1e-14] = 0.0
    symbol_y[np.abs(symbol_y) < 1e-14] = 0.0
    eigenvalues = -(symbol_x * symbol_x + symbol_y * symbol_y)
    div_force_spectrum = 1j * (
        symbol_x * np.fft.fft2(force[..., 0])
        + symbol_y * np.fft.fft2(force[..., 1])
    )
    pressure_spectrum = np.zeros_like(div_force_spectrum)
    resolvable = eigenvalues < -1e-28
    pressure_spectrum[resolvable] = (
        div_force_spectrum[resolvable] / eigenvalues[resolvable]
    )
    pressure_potential = np.fft.ifft2(pressure_spectrum).real
    pressure_potential -= np.mean(pressure_potential)
    density = params.density(order_parameter)
    pressure = pressure_potential / density
    if not np.allclose(density, density.flat[0], rtol=0.0, atol=1e-14):
        # The continuum identity grad(rho*p)=Fcap is not an exact product
        # rule for the lattice stencil. Refine p by solving the discrete
        # least-squares problem grad(p)+p*grad(log(rho)) ~= Fcap/rho.
        grad_log_density = gradient(density) / density[..., None]
        capillary_acceleration = force / density[..., None]

        def apply_operator(candidate: np.ndarray) -> np.ndarray:
            return gradient(candidate) + candidate[..., None] * grad_log_density

        def apply_adjoint(vector: np.ndarray) -> np.ndarray:
            divergence = (
                gradient(vector[..., 0])[..., 0]
                + gradient(vector[..., 1])[..., 1]
            )
            return -divergence + np.sum(grad_log_density * vector, axis=-1)

        def normal_operator(candidate: np.ndarray) -> np.ndarray:
            return apply_adjoint(apply_operator(candidate))

        pressure_candidate = pressure.copy()
        right_hand_side = apply_adjoint(capillary_acceleration)
        residual = right_hand_side - normal_operator(pressure_candidate)
        direction = residual.copy()
        residual_norm_squared = float(np.sum(residual * residual))
        target_norm = 1e-10 * max(1.0, np.sqrt(residual_norm_squared))
        for _iteration in range(max(200, 2 * ny * nx)):
            if np.sqrt(residual_norm_squared) <= target_norm:
                break
            applied = normal_operator(direction)
            denominator = float(np.sum(direction * applied))
            if denominator <= 0.0:
                break
            step_size = residual_norm_squared / denominator
            pressure_candidate += step_size * direction
            residual -= step_size * applied
            next_norm_squared = float(np.sum(residual * residual))
            if np.sqrt(next_norm_squared) <= target_norm:
                residual_norm_squared = next_norm_squared
                break
            direction = residual + (next_norm_squared / residual_norm_squared) * direction
            residual_norm_squared = next_norm_squared
        # Fix the transformed-pressure gauge by requiring mean(rho*p)=0.
        pressure_candidate -= np.mean(density * pressure_candidate) / density
        baseline_residual = (
            capillary_acceleration
            - gradient(pressure)
            - pressure[..., None] * grad_log_density
        )
        candidate_residual = (
            capillary_acceleration
            - gradient(pressure_candidate)
            - pressure_candidate[..., None] * grad_log_density
        )
        if np.max(np.abs(candidate_residual)) < np.max(np.abs(baseline_residual)):
            pressure = pressure_candidate
    balanced_force = _hydrodynamic_force(
        order_parameter,
        pressure,
        zeros,
        mu,
        params,
    )
    unbalanced_force = balanced_force - density[..., None] * gradient(pressure)
    unbalanced_divergence = (
        gradient(unbalanced_force[..., 0])[..., 0]
        + gradient(unbalanced_force[..., 1])[..., 1]
    )
    diagnostics = CapillaryPressureDiagnostics(
        max_capillary_force=float(np.max(np.abs(force))),
        max_unbalanced_force=float(np.max(np.abs(unbalanced_force))),
        max_unbalanced_force_divergence=float(np.max(np.abs(unbalanced_divergence))),
        pressure_mean=float(np.mean(pressure)),
    )
    return pressure, diagnostics


def macros(state: LBMState, params: LBMParameters) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode phase, transformed pressure, velocity, chemical potential, and force.

    The returned pressure is the LB model's transformed ``p=(p_h +
    kappa*|grad(phi)|^2)/rho``. Use :func:`physical_pressure` for bulk
    hydrodynamic pressure and Laplace-pressure diagnostics.
    """
    _validate_state(state)
    phi = np.sum(state.phase, axis=-1)
    if np.min(phi) < -1.0 or np.max(phi) > 1.0:
        raise ValueError("phase populations reconstruct phi outside [-1, 1]")
    pressure = CS2 * np.sum(state.flow, axis=-1)
    mu = chemical_potential(phi, params)
    _, raw_momentum = _moments(state.flow)
    density = params.density(phi)
    velocity = raw_momentum.copy()
    for _ in range(params.force_max_iterations):
        force = _hydrodynamic_force(phi, pressure, velocity, mu, params)
        next_velocity = raw_momentum + force / (2.0 * density[..., None])
        difference = float(np.max(np.abs(next_velocity - velocity)))
        scale = max(1.0, float(np.max(np.abs(next_velocity))))
        velocity = next_velocity
        if difference <= params.force_tolerance * scale:
            break
    else:
        raise ArithmeticError("velocity/force fixed point did not converge")
    force = _hydrodynamic_force(phi, pressure, velocity, mu, params)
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
    density = params.density(phi)
    force = _hydrodynamic_force(phi, pressure_array, velocity, mu, params)
    flow_source = _flow_source(velocity, force, gradient(pressure_array), density)
    flow = _pressure_equilibrium(pressure_array, velocity) - 0.5 * flow_source
    phase = _phase_equilibrium(phi, velocity, mu, params)
    state = LBMState(flow=flow, phase=phase)
    if not np.isfinite(state.flow).all() or not np.isfinite(state.phase).all():
        raise ValueError("initialization generated non-finite populations")
    return state


def _collide_state(
    state: LBMState,
    params: LBMParameters,
) -> tuple[LBMState, np.ndarray, np.ndarray, np.ndarray]:
    """Collide locally and return the source phase, density, and velocity."""
    _validate_state(state)
    phi, pressure, velocity, mu, force = macros(state, params)
    speed = np.sqrt(np.sum(velocity * velocity, axis=-1))
    max_speed = float(np.max(speed))
    max_mach = max_speed / np.sqrt(CS2)
    if max_mach > params.max_mach:
        raise ValueError(f"low-Mach limit exceeded: Ma={max_mach:.6g}")

    grad_pressure = gradient(pressure)
    density = params.density(phi)
    nu = params.kinematic_viscosity(phi)
    grad_velocity = _velocity_gradient(velocity)
    strain_twice = grad_velocity + np.swapaxes(grad_velocity, -1, -2)
    viscous_force = _divergence_tensor(nu[..., None, None] * strain_twice)
    acceleration = (
        -grad_pressure
        + viscous_force
        + force / density[..., None]
    )
    phase_eq = _phase_equilibrium(phi, velocity, mu, params)
    flow_eq = _pressure_equilibrium(pressure, velocity)
    phase_source = _phase_source(phi, acceleration)
    flow_source = _flow_source(velocity, force, grad_pressure, density)

    phase_post = state.phase - (state.phase - phase_eq) / params.tau_phase
    phase_post += (1.0 - 0.5 / params.tau_phase) * phase_source
    tau_flow = params.tau_flow(phi)
    flow_post = state.flow - (state.flow - flow_eq) / tau_flow[..., None]
    flow_post += (1.0 - 0.5 / tau_flow[..., None]) * flow_source
    collided = LBMState(flow=flow_post, phase=phase_post, step=state.step)
    if not np.isfinite(collided.flow).all() or not np.isfinite(collided.phase).all():
        raise ArithmeticError("local collision produced non-finite populations")
    return collided, phi, density, velocity


def collide(
    state: LBMState,
    params: LBMParameters = LBMParameters(),
) -> LBMState:
    """Return post-collision populations without applying spatial streaming."""
    collided, _phi, _density, _velocity = _collide_state(state, params)
    return collided


def stream(state: LBMState) -> LBMState:
    """Stream already-collided populations one periodic D2Q9 link step."""
    _validate_state(state)
    phase_streamed = np.empty_like(state.phase)
    flow_streamed = np.empty_like(state.flow)
    for i in range(9):
        phase_streamed[..., i] = _shift(state.phase[..., i], i, 1)
        flow_streamed[..., i] = _shift(state.flow[..., i], i, 1)
    return LBMState(flow=flow_streamed, phase=phase_streamed, step=state.step + 1)


def _step_diagnostics(
    source_phi: np.ndarray,
    source_density: np.ndarray,
    source_velocity: np.ndarray,
    result: LBMState,
    params: LBMParameters,
) -> LBMDiagnostics:
    phi_new, _, velocity_new, _, _ = macros(result, params)
    if np.min(phi_new) < -1.0 or np.max(phi_new) > 1.0:
        raise ValueError("phase LBM left [-1, 1]; reduce mobility/timestep or revise parameters")
    max_mach_new = float(np.max(np.sqrt(np.sum(velocity_new * velocity_new, axis=-1)))) / np.sqrt(CS2)
    if max_mach_new > params.max_mach:
        raise ValueError(f"low-Mach limit exceeded after streaming: Ma={max_mach_new:.6g}")
    divergence = gradient(velocity_new[..., 0])[..., 0] + gradient(velocity_new[..., 1])[..., 1]
    phase_before = float(np.sum(source_phi))
    phase_after = float(np.sum(phi_new))
    if abs(phase_after - phase_before) > 1e-10 * max(1.0, abs(phase_before)):
        raise ArithmeticError("periodic D2Q9 phase streaming failed global conservation")
    mixture_mass_before = float(np.sum(source_density))
    mixture_mass_after = float(np.sum(params.density(phi_new)))
    if abs(mixture_mass_after - mixture_mass_before) > 1e-10 * max(1.0, abs(mixture_mass_before)):
        raise ArithmeticError("periodic D2Q9 phase update changed total mixture mass")
    momentum_before = np.sum(source_density[..., None] * source_velocity, axis=(0, 1))
    momentum_after = np.sum(params.density(phi_new)[..., None] * velocity_new, axis=(0, 1))
    body_force_impulse = mixture_mass_before * np.asarray(params.gravity, dtype=np.float64)
    momentum_residual = momentum_after - momentum_before - body_force_impulse
    return LBMDiagnostics(
        order_parameter_before=phase_before,
        order_parameter_after=phase_after,
        mixture_mass_before=mixture_mass_before,
        mixture_mass_after=mixture_mass_after,
        physical_momentum_before=tuple(float(value) for value in momentum_before),
        physical_momentum_after=tuple(float(value) for value in momentum_after),
        body_force_impulse=tuple(float(value) for value in body_force_impulse),
        momentum_balance_residual=tuple(float(value) for value in momentum_residual),
        max_speed=float(np.max(np.sqrt(np.sum(velocity_new * velocity_new, axis=-1)))),
        max_mach=max_mach_new,
        max_divergence=float(np.max(np.abs(divergence))),
        min_phi=float(np.min(phi_new)),
        max_phi=float(np.max(phi_new)),
    )


def step(
    state: LBMState,
    params: LBMParameters = LBMParameters(),
) -> tuple[LBMState, LBMDiagnostics]:
    """Apply local BGK collision followed by periodic D2Q9 streaming."""
    collided, phi, density, velocity = _collide_state(state, params)
    result = stream(collided)
    return result, _step_diagnostics(phi, density, velocity, result, params)
