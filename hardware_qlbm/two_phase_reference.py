"""Independent small-grid direct-DFT oracle for ``two_phase_solver``.

Every derivative is evaluated with scalar DFT sums and the pressure projection
is solved as a dense linear system. This deliberately slow path is limited to
16 cells and is used only to cross-check the vectorized timestep on the current
4x4 validation configuration.
"""
from __future__ import annotations

import numpy as np

import two_phase_solver as solver


def _wave(index: int, length: int, dx: float) -> float:
    value = float(np.fft.fftfreq(length, d=dx)[index]) * (2.0 * np.pi)
    if length % 2 == 0 and index == length // 2:
        return 0.0
    return value


def _fourier_operator(field: np.ndarray, dx: float, operator: str, axis: int | None = None) -> np.ndarray:
    """Direct scalar DFT/IDFT evaluation, independent of the production FFT path."""
    a = np.asarray(field, dtype=np.float64)
    ny, nx = a.shape
    spectrum = np.zeros((ny, nx), dtype=np.complex128)
    for ky_index in range(ny):
        for kx_index in range(nx):
            value = 0.0j
            for y in range(ny):
                for x in range(nx):
                    angle = -2.0 * np.pi * (ky_index * y / ny + kx_index * x / nx)
                    value += a[y, x] * np.exp(1j * angle)
            spectrum[ky_index, kx_index] = value

    result = np.zeros((ny, nx), dtype=np.complex128)
    for y in range(ny):
        for x in range(nx):
            value = 0.0j
            for ky_index in range(ny):
                ky = _wave(ky_index, ny, dx)
                for kx_index in range(nx):
                    kx = _wave(kx_index, nx, dx)
                    if operator == "gradient":
                        multiplier = 1j * (kx if axis == 0 else ky)
                    elif operator == "laplacian":
                        multiplier = -(kx * kx + ky * ky)
                    else:
                        raise ValueError(f"unknown scalar spectral operator: {operator}")
                    angle = 2.0 * np.pi * (ky_index * y / ny + kx_index * x / nx)
                    value += spectrum[ky_index, kx_index] * multiplier * np.exp(1j * angle)
            result[y, x] = value / (ny * nx)
    return result.real


def _gradient(field: np.ndarray, dx: float) -> np.ndarray:
    result = np.empty(field.shape + (2,), dtype=np.float64)
    result[..., 0] = _fourier_operator(field, dx, "gradient", axis=0)
    result[..., 1] = _fourier_operator(field, dx, "gradient", axis=1)
    return result


def _laplacian(field: np.ndarray, dx: float) -> np.ndarray:
    return _fourier_operator(field, dx, "laplacian")


def _divergence(vector: np.ndarray, dx: float) -> np.ndarray:
    return (
        _fourier_operator(vector[..., 0], dx, "gradient", axis=0)
        + _fourier_operator(vector[..., 1], dx, "gradient", axis=1)
    )


def _tensor_divergence(tensor: np.ndarray, dx: float) -> np.ndarray:
    ny, nx = tensor.shape[:2]
    result = np.zeros((ny, nx, 2), dtype=np.float64)
    for component in range(2):
        result[..., component] = (
            _fourier_operator(tensor[..., component, 0], dx, "gradient", axis=0)
            + _fourier_operator(tensor[..., component, 1], dx, "gradient", axis=1)
        )
    return result


def free_energy(phi: np.ndarray, params: solver.TwoPhaseParameters) -> float:
    """Evaluate the free energy using the scalar direct-DFT gradient oracle."""
    order_parameter = np.asarray(phi, dtype=np.float64)
    if order_parameter.ndim != 2 or min(order_parameter.shape) < 4:
        raise ValueError("phi must be a two-dimensional periodic grid of at least 4x4")
    if not np.isfinite(order_parameter).all():
        raise ValueError("phi must contain only finite values")
    if np.min(order_parameter) < -1.0 or np.max(order_parameter) > 1.0:
        raise ValueError("phase field must remain in [-1, 1]")
    gradient = _gradient(order_parameter, params.dx)
    density = (
        0.25 * params.bulk_energy * (order_parameter * order_parameter - 1.0) ** 2
        + 0.5 * params.gradient_energy * np.sum(gradient * gradient, axis=-1)
    )
    return float(sum(float(value) for value in density.flat) * params.dx * params.dx)


def step(
    state: solver.TwoPhaseState,
    params: solver.TwoPhaseParameters = solver.TwoPhaseParameters(),
) -> tuple[solver.TwoPhaseState, solver.StepDiagnostics]:
    """Advance one step using scalar transforms and a dense pressure solve."""
    shape = solver._check_state(state, params)
    if int(np.prod(shape)) > 16:
        raise ValueError("the independent scalar oracle is limited to at most 16 cells")
    phi = np.asarray(state.phi, dtype=np.float64)
    velocity = np.asarray(state.velocity, dtype=np.float64)
    ny, nx = shape
    dx2 = params.dx * params.dx

    rho = 0.5 * (params.rho_liquid * (1.0 + phi) + params.rho_gas * (1.0 - phi))
    eta = 0.5 * (
        params.viscosity_liquid * (1.0 + phi)
        + params.viscosity_gas * (1.0 - phi)
    )
    mu = params.bulk_energy * phi * (phi * phi - 1.0) - params.gradient_energy * _laplacian(phi, params.dx)
    grad_mu = _gradient(mu, params.dx)
    phi_velocity = phi[..., None] * velocity
    phi_new = phi + params.dt * (
        -_divergence(phi_velocity, params.dx)
        + params.mobility * _laplacian(mu, params.dx)
    )
    if np.min(phi_new) < -1.0 or np.max(phi_new) > 1.0:
        raise ValueError("explicit Cahn--Hilliard step left [-1, 1]; reduce dt or revise the model")
    rho_new = 0.5 * (
        params.rho_liquid * (1.0 + phi_new)
        + params.rho_gas * (1.0 - phi_new)
    )

    density_slope = 0.5 * (params.rho_liquid - params.rho_gas)
    diffusive_flux = -density_slope * params.mobility * grad_mu
    mass_flux_velocity = rho[..., None] * velocity + diffusive_flux
    advective_tensor = mass_flux_velocity[..., :, None] * velocity[..., None, :]
    advective_force = _tensor_divergence(advective_tensor, params.dx)

    grad_velocity = np.empty((ny, nx, 2, 2), dtype=np.float64)
    for component in range(2):
        grad_velocity[..., component, :] = _gradient(velocity[..., component], params.dx)
    strain_twice = grad_velocity + np.swapaxes(grad_velocity, -1, -2)
    viscous_tensor = eta[..., None, None] * strain_twice
    viscous_force = _tensor_divergence(viscous_tensor, params.dx)
    grad_phi = _gradient(phi, params.dx)
    capillary_stress = params.gradient_energy * (
        np.sum(grad_phi * grad_phi, axis=-1)[..., None, None] * np.eye(2)
        - grad_phi[..., :, None] * grad_phi[..., None, :]
    )
    capillary_force = _tensor_divergence(capillary_stress, params.dx)
    gravity = rho[..., None] * np.asarray(params.gravity, dtype=np.float64)
    momentum = rho[..., None] * velocity
    momentum_star = momentum + params.dt * (
        -advective_force + viscous_force + capillary_force + gravity
    )
    velocity_star = momentum_star / rho_new[..., None]

    rhs = -_divergence(velocity_star, params.dx) / params.dt
    rhs -= np.sum(rhs) / (ny * nx)
    matrix = np.empty((ny * nx, ny * nx), dtype=np.float64)
    for column in range(ny * nx):
        basis = np.zeros((ny, nx), dtype=np.float64)
        basis.flat[column] = 1.0
        matrix[:, column] = (
            -_divergence((1.0 / rho_new)[..., None] * _gradient(basis, params.dx), params.dx)
        ).ravel()
    gauge = np.ones((1, ny * nx), dtype=np.float64) / (ny * nx)
    augmented = np.vstack((matrix, gauge))
    target = np.concatenate((rhs.ravel(), np.zeros(1, dtype=np.float64)))
    pressure = np.linalg.lstsq(augmented, target, rcond=None)[0].reshape(ny, nx)
    pressure -= np.mean(pressure)
    residual = float(np.linalg.norm((matrix @ pressure.ravel() - rhs.ravel())))
    velocity_new = velocity_star - params.dt * (1.0 / rho_new)[..., None] * _gradient(
        pressure, params.dx
    )

    phase_mass_before = float(sum(float(v) for v in phi.flat) * dx2)
    phase_mass_after = float(sum(float(v) for v in phi_new.flat) * dx2)
    mixture_mass_before = float(sum(float(v) for v in rho.flat) * dx2)
    mixture_mass_after = float(sum(float(v) for v in rho_new.flat) * dx2)
    next_state = solver.TwoPhaseState(
        phi=phi_new,
        velocity=velocity_new,
        pressure=pressure,
        step=state.step + 1,
    )
    diagnostics = solver.StepDiagnostics(
        phase_mass_before=phase_mass_before,
        phase_mass_after=phase_mass_after,
        mixture_mass_before=mixture_mass_before,
        mixture_mass_after=mixture_mass_after,
        max_divergence=float(np.max(np.abs(_divergence(velocity_new, params.dx)))),
        pressure_iterations=0,
        pressure_residual=residual,
        min_phi=float(np.min(phi_new)),
        max_phi=float(np.max(phi_new)),
    )
    return next_state, diagnostics
