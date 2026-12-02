"""Periodic incompressible Navier--Stokes/Cahn--Hilliard reference solver.

This is the first complete continuum time-step for the new two-phase model.
It is a classical NumPy solver and does not execute a quantum circuit. The
separate ``two_phase_reference`` module implements the same discrete equations
through scalar direct-DFT operations for small-grid cross-checks.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class TwoPhaseParameters:
    """Dimensional model parameters; all values must use a consistent unit set."""

    rho_liquid: float = 1.0
    rho_gas: float = 1.0
    viscosity_liquid: float = 0.1
    viscosity_gas: float = 0.1
    mobility: float = 0.01
    bulk_energy: float = 0.04
    gradient_energy: float = 0.02
    dx: float = 1.0
    dt: float = 0.001
    gravity: tuple[float, float] = (0.0, 0.0)
    pressure_tolerance: float = 1e-11
    divergence_tolerance: float = 1e-9
    pressure_max_iterations: int = 2000

    def __post_init__(self) -> None:
        positive = (
            self.rho_liquid,
            self.rho_gas,
            self.viscosity_liquid,
            self.viscosity_gas,
            self.bulk_energy,
            self.gradient_energy,
            self.dx,
            self.dt,
            self.pressure_tolerance,
            self.divergence_tolerance,
        )
        if not np.isfinite(positive).all() or min(positive) <= 0.0:
            raise ValueError("densities, viscosities, energies, dx, dt and tolerance must be positive")
        if not np.isfinite(self.mobility) or self.mobility < 0.0:
            raise ValueError("mobility must be finite and nonnegative")
        if len(self.gravity) != 2 or not np.isfinite(self.gravity).all():
            raise ValueError("gravity must contain two finite components")
        if self.pressure_max_iterations < 1:
            raise ValueError("pressure_max_iterations must be positive")


@dataclass(frozen=True)
class TwoPhaseState:
    """Cell-centered phase field, velocity, and pressure on a periodic grid."""

    phi: np.ndarray  # shape (ny, nx), liquid=+1 and gas=-1
    velocity: np.ndarray  # shape (ny, nx, 2)
    pressure: np.ndarray  # shape (ny, nx), gauge is arbitrary
    step: int = 0


@dataclass(frozen=True)
class StepDiagnostics:
    phase_mass_before: float
    phase_mass_after: float
    mixture_mass_before: float
    mixture_mass_after: float
    max_divergence: float
    pressure_iterations: int
    pressure_residual: float
    min_phi: float
    max_phi: float


@lru_cache(maxsize=32)
def _wave_numbers(shape: tuple[int, int], dx: float) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = shape
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dx)
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    # A real-valued Fourier derivative has an ambiguous even-grid Nyquist mode.
    # Setting that derivative to zero preserves conjugate symmetry.
    if ny % 2 == 0:
        ky[ny // 2] = 0.0
    if nx % 2 == 0:
        kx[nx // 2] = 0.0
    return np.meshgrid(kx, ky)


def _check_state(state: TwoPhaseState, params: TwoPhaseParameters) -> tuple[int, int]:
    phi = np.asarray(state.phi, dtype=np.float64)
    velocity = np.asarray(state.velocity, dtype=np.float64)
    pressure = np.asarray(state.pressure, dtype=np.float64)
    if phi.ndim != 2 or min(phi.shape) < 4:
        raise ValueError("phi must be a two-dimensional periodic grid of at least 4x4")
    if velocity.shape != phi.shape + (2,) or pressure.shape != phi.shape:
        raise ValueError("velocity and pressure shapes must match phi")
    if not (np.isfinite(phi).all() and np.isfinite(velocity).all() and np.isfinite(pressure).all()):
        raise ValueError("state fields must be finite")
    if np.min(phi) < -1.0 or np.max(phi) > 1.0:
        raise ValueError("phase field must remain in [-1, 1]; clipping is not applied")
    if state.step < 0:
        raise ValueError("step must be nonnegative")
    return phi.shape


def gradient(field: np.ndarray, dx: float = 1.0) -> np.ndarray:
    """Periodic Fourier gradient; final axis is (x, y)."""
    a = np.asarray(field, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("gradient expects a scalar 2D field")
    kx, ky = _wave_numbers(a.shape, float(dx))
    spectrum = np.fft.fft2(a)
    gx = np.fft.ifft2(1j * kx * spectrum).real
    gy = np.fft.ifft2(1j * ky * spectrum).real
    return np.stack((gx, gy), axis=-1)


def laplacian(field: np.ndarray, dx: float = 1.0) -> np.ndarray:
    """Periodic Fourier Laplacian."""
    a = np.asarray(field, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("laplacian expects a scalar 2D field")
    kx, ky = _wave_numbers(a.shape, float(dx))
    return np.fft.ifft2(-(kx * kx + ky * ky) * np.fft.fft2(a)).real


def divergence(vector: np.ndarray, dx: float = 1.0) -> np.ndarray:
    """Periodic Fourier divergence of a 2D vector field."""
    v = np.asarray(vector, dtype=np.float64)
    if v.ndim != 3 or v.shape[-1] != 2:
        raise ValueError("divergence expects shape (ny, nx, 2)")
    return gradient(v[..., 0], dx)[..., 0] + gradient(v[..., 1], dx)[..., 1]


def _divergence_tensor(tensor: np.ndarray, dx: float) -> np.ndarray:
    """Divergence of T[i,j], returned as the vector sum_j d_j T[i,j]."""
    result = np.empty(tensor.shape[:2] + (2,), dtype=np.float64)
    for component in range(2):
        result[..., component] = (
            gradient(tensor[..., component, 0], dx)[..., 0]
            + gradient(tensor[..., component, 1], dx)[..., 1]
        )
    return result


def mixture_density(phi: np.ndarray, params: TwoPhaseParameters) -> np.ndarray:
    """Linear volume-fraction blend; phi=+1 is liquid and phi=-1 is gas."""
    return 0.5 * (params.rho_liquid * (1.0 + phi) + params.rho_gas * (1.0 - phi))


def dynamic_viscosity(phi: np.ndarray, params: TwoPhaseParameters) -> np.ndarray:
    """Linear volume-fraction blend of dynamic viscosities."""
    return 0.5 * (
        params.viscosity_liquid * (1.0 + phi)
        + params.viscosity_gas * (1.0 - phi)
    )


def capillary_force(phi: np.ndarray, params: TwoPhaseParameters) -> np.ndarray:
    """Return a conservative discrete Korteweg force density on a periodic grid.

    The stress-divergence form is equivalent to ``-phi * grad(mu)`` in the
    continuum momentum equation up to a scalar pressure gradient. Keeping it
    in divergence form makes the discrete domain-integrated internal force
    vanish under the periodic Fourier derivative, including aliased fields.
    """
    order_parameter = np.asarray(phi, dtype=np.float64)
    if order_parameter.ndim != 2 or min(order_parameter.shape) < 4:
        raise ValueError("phi must be a two-dimensional periodic grid of at least 4x4")
    if not np.isfinite(order_parameter).all():
        raise ValueError("phi must contain only finite values")
    grad_phi = gradient(order_parameter, params.dx)
    capillary_stress = params.gradient_energy * (
        np.sum(grad_phi * grad_phi, axis=-1)[..., None, None] * np.eye(2)
        - grad_phi[..., :, None] * grad_phi[..., None, :]
    )
    return _divergence_tensor(capillary_stress, params.dx)


def chemical_potential(phi: np.ndarray, params: TwoPhaseParameters) -> np.ndarray:
    """Variational derivative of the double-well plus square-gradient energy."""
    return params.bulk_energy * phi * (phi * phi - 1.0) - params.gradient_energy * laplacian(phi, params.dx)


def free_energy(phi: np.ndarray, params: TwoPhaseParameters) -> float:
    """Return the periodic discrete free energy for the declared spectral model.

    The gradient term uses the same Fourier derivative as ``chemical_potential``;
    the resulting discrete functional therefore has that chemical potential as
    its variational derivative, including the even-grid Nyquist convention.
    """
    order_parameter = np.asarray(phi, dtype=np.float64)
    if order_parameter.ndim != 2 or min(order_parameter.shape) < 4:
        raise ValueError("phi must be a two-dimensional periodic grid of at least 4x4")
    if not np.isfinite(order_parameter).all():
        raise ValueError("phi must contain only finite values")
    if np.min(order_parameter) < -1.0 or np.max(order_parameter) > 1.0:
        raise ValueError("phase field must remain in [-1, 1]")
    grad_phi = gradient(order_parameter, params.dx)
    density = (
        0.25 * params.bulk_energy * (order_parameter * order_parameter - 1.0) ** 2
        + 0.5 * params.gradient_energy * np.sum(grad_phi * grad_phi, axis=-1)
    )
    return float(np.sum(density) * params.dx * params.dx)


def phase_rhs(phi: np.ndarray, velocity: np.ndarray, params: TwoPhaseParameters) -> np.ndarray:
    """Conservative Cahn--Hilliard right-hand side."""
    mu = chemical_potential(phi, params)
    advective_flux = phi[..., None] * velocity
    return -divergence(advective_flux, params.dx) + params.mobility * laplacian(mu, params.dx)


def _pressure_projection(
    velocity_star: np.ndarray,
    density: np.ndarray,
    params: TwoPhaseParameters,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Variable-density periodic projection with a Fourier-PCG pressure solve."""
    inverse_density = 1.0 / density
    rhs = -divergence(velocity_star, params.dx) / params.dt
    rhs -= np.mean(rhs)

    def operator(pressure: np.ndarray) -> np.ndarray:
        return -divergence(inverse_density[..., None] * gradient(pressure, params.dx), params.dx)

    # Approximate A=-div((1/rho) grad) by -mean(1/rho)*laplacian and invert
    # that periodic operator spectrally. Zero derivative/Nyquist modes retain
    # the same gauge convention as the production gradient and divergence.
    kx, ky = _wave_numbers(density.shape, float(params.dx))
    preconditioner_eigenvalues = float(np.mean(inverse_density)) * (kx * kx + ky * ky)
    invertible_modes = preconditioner_eigenvalues > 0.0

    def precondition(residual: np.ndarray) -> np.ndarray:
        """Apply the inverse mean-coefficient Fourier Laplacian on its range."""
        spectrum = np.fft.fft2(residual)
        preconditioned_spectrum = np.zeros_like(spectrum)
        np.divide(
            spectrum,
            preconditioner_eigenvalues,
            out=preconditioned_spectrum,
            where=invertible_modes,
        )
        return np.fft.ifft2(preconditioned_spectrum).real

    pressure = np.zeros_like(density)
    residual = rhs.copy()
    residual_squared = float(np.vdot(residual, residual).real)
    rhs_norm = max(float(np.sqrt(residual_squared)), 1.0)
    target = params.pressure_tolerance * rhs_norm
    preconditioned_residual = precondition(residual)
    residual_preconditioned_inner = float(
        np.vdot(residual, preconditioned_residual).real
    )
    if residual_squared > target * target and (
        residual_preconditioned_inner <= 0.0
        or not np.isfinite(residual_preconditioned_inner)
    ):
        raise ArithmeticError("pressure preconditioner lost positive definiteness")
    direction = preconditioned_residual.copy()
    iterations = 0
    while np.sqrt(residual_squared) > target and iterations < params.pressure_max_iterations:
        image = operator(direction)
        denominator = float(np.vdot(direction, image).real)
        if denominator <= 0.0 or not np.isfinite(denominator):
            raise ArithmeticError("pressure operator lost positive semidefiniteness")
        step_scale = residual_preconditioned_inner / denominator
        pressure += step_scale * direction
        residual -= step_scale * image
        next_residual_squared = float(np.vdot(residual, residual).real)
        iterations += 1
        if next_residual_squared <= target * target:
            residual_squared = next_residual_squared
            break
        next_preconditioned_residual = precondition(residual)
        next_residual_preconditioned_inner = float(
            np.vdot(residual, next_preconditioned_residual).real
        )
        if (
            next_residual_preconditioned_inner <= 0.0
            or not np.isfinite(next_residual_preconditioned_inner)
        ):
            raise ArithmeticError("pressure preconditioner lost positive definiteness")
        direction = next_preconditioned_residual + (
            next_residual_preconditioned_inner / residual_preconditioned_inner
        ) * direction
        residual_preconditioned_inner = next_residual_preconditioned_inner
        residual_squared = next_residual_squared

    pressure -= np.mean(pressure)
    residual_norm = float(np.linalg.norm(operator(pressure) - rhs))
    if residual_norm > 5.0 * target:
        raise ArithmeticError(
            f"periodic pressure solve did not converge: residual={residual_norm:.3e}, target={target:.3e}"
        )
    projected = velocity_star - params.dt * inverse_density[..., None] * gradient(pressure, params.dx)
    return projected, pressure, iterations, residual_norm


def step(
    state: TwoPhaseState,
    params: TwoPhaseParameters = TwoPhaseParameters(),
) -> tuple[TwoPhaseState, StepDiagnostics]:
    """Advance one explicit phase-field/momentum step with a pressure projection.

    The timestep is first-order in time. Periodic spectral derivatives make all
    flux divergences telescope to zero up to floating-point roundoff. No phase
    clipping is used: a step that leaves the declared order-parameter interval
    is rejected.
    """
    shape = _check_state(state, params)
    phi = np.asarray(state.phi, dtype=np.float64)
    velocity = np.asarray(state.velocity, dtype=np.float64)
    dx2 = params.dx * params.dx

    rho = mixture_density(phi, params)
    eta = dynamic_viscosity(phi, params)
    mu = chemical_potential(phi, params)
    grad_mu = gradient(mu, params.dx)
    # Conserved phase update; rho(phi) is updated from this same field.
    phi_new = phi + params.dt * phase_rhs(phi, velocity, params)
    if np.min(phi_new) < -1.0 or np.max(phi_new) > 1.0:
        raise ValueError("explicit Cahn--Hilliard step left [-1, 1]; reduce dt or revise the model")
    rho_new = mixture_density(phi_new, params)

    # The Cahn--Hilliard diffusion induces a conservative mixture mass flux.
    density_slope = 0.5 * (params.rho_liquid - params.rho_gas)
    diffusive_mass_flux = -density_slope * params.mobility * grad_mu
    mass_flux_velocity = rho[..., None] * velocity + diffusive_mass_flux
    advective_momentum_flux = mass_flux_velocity[..., :, None] * velocity[..., None, :]
    advective_momentum = _divergence_tensor(advective_momentum_flux, params.dx)

    grad_velocity = np.stack(
        (gradient(velocity[..., 0], params.dx), gradient(velocity[..., 1], params.dx)), axis=-2
    )
    strain_twice = grad_velocity + np.swapaxes(grad_velocity, -1, -2)
    viscous_stress = eta[..., None, None] * strain_twice
    viscous_force = _divergence_tensor(viscous_stress, params.dx)
    capillary_momentum_force = capillary_force(phi, params)
    body_force = rho[..., None] * np.asarray(params.gravity, dtype=np.float64)

    momentum = rho[..., None] * velocity
    momentum_star = momentum + params.dt * (
        -advective_momentum + viscous_force + capillary_momentum_force + body_force
    )
    velocity_star = momentum_star / rho_new[..., None]
    velocity_new, pressure_increment, iterations, pressure_residual = _pressure_projection(
        velocity_star, rho_new, params
    )
    max_divergence = float(np.max(np.abs(divergence(velocity_new, params.dx))))
    divergence_limit = params.divergence_tolerance * max(
        1.0, float(np.max(np.abs(velocity_star)))
    )
    if max_divergence > divergence_limit:
        raise ArithmeticError(
            f"pressure projection divergence {max_divergence:.3e} exceeds {divergence_limit:.3e}"
        )

    phase_mass_before = float(np.sum(phi) * dx2)
    phase_mass_after = float(np.sum(phi_new) * dx2)
    mixture_mass_before = float(np.sum(rho) * dx2)
    mixture_mass_after = float(np.sum(rho_new) * dx2)
    phase_tolerance = 5e-11 * max(1.0, abs(phase_mass_before))
    mixture_tolerance = 5e-11 * max(1.0, abs(mixture_mass_before))
    if abs(phase_mass_after - phase_mass_before) > phase_tolerance:
        raise ArithmeticError("periodic phase update violated global conservation")
    if abs(mixture_mass_after - mixture_mass_before) > mixture_tolerance:
        raise ArithmeticError("phase-derived mixture mass changed beyond roundoff")
    if not np.isfinite(velocity_new).all() or not np.isfinite(pressure_increment).all():
        raise ArithmeticError("timestep produced a non-finite hydrodynamic field")

    next_state = TwoPhaseState(
        phi=phi_new,
        velocity=velocity_new,
        pressure=pressure_increment,
        step=state.step + 1,
    )
    diagnostics = StepDiagnostics(
        phase_mass_before=phase_mass_before,
        phase_mass_after=phase_mass_after,
        mixture_mass_before=mixture_mass_before,
        mixture_mass_after=mixture_mass_after,
        max_divergence=max_divergence,
        pressure_iterations=iterations,
        pressure_residual=pressure_residual,
        min_phi=float(np.min(phi_new)),
        max_phi=float(np.max(phi_new)),
    )
    return next_state, diagnostics
