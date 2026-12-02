"""Independent scalar-loop D2Q9 reference for the kinetic timestep."""

from __future__ import annotations

import numpy as np

from . import solver as lbm

CS2 = 1.0 / 3.0
VELOCITIES = (
    (0, 0),
    (-1, 0),
    (0, -1),
    (1, 0),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
)
WEIGHTS = (
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
)


def _neighbor(
    field: np.ndarray, y: int, x: int, direction: int, sign: int = 1
) -> float:
    cx, cy = VELOCITIES[direction]
    return float(
        field[(y + sign * cy) % field.shape[0], (x + sign * cx) % field.shape[1]]
    )


def _gradient(field: np.ndarray) -> np.ndarray:
    ny, nx = field.shape
    result = np.zeros((ny, nx, 2), dtype=np.float64)
    for y in range(ny):
        for x in range(nx):
            for i in range(1, 9):
                cx, cy = VELOCITIES[i]
                value = WEIGHTS[i] * _neighbor(field, y, x, i) / CS2
                result[y, x, 0] += value * cx
                result[y, x, 1] += value * cy
    return result


def _laplacian(field: np.ndarray) -> np.ndarray:
    ny, nx = field.shape
    result = np.zeros((ny, nx), dtype=np.float64)
    for y in range(ny):
        for x in range(nx):
            for i in range(1, 9):
                result[y, x] += WEIGHTS[i] * (
                    _neighbor(field, y, x, i) - float(field[y, x])
                )
    return 2.0 * result / CS2


def _velocity_gradient(velocity: np.ndarray) -> np.ndarray:
    result = np.empty(velocity.shape[:2] + (2, 2), dtype=np.float64)
    for component in range(2):
        result[..., component, :] = _gradient(velocity[..., component])
    return result


def _tensor_divergence(tensor: np.ndarray) -> np.ndarray:
    ny, nx = tensor.shape[:2]
    result = np.zeros((ny, nx, 2), dtype=np.float64)
    for component in range(2):
        result[..., component] = (
            _gradient(tensor[..., component, 0])[..., 0]
            + _gradient(tensor[..., component, 1])[..., 1]
        )
    return result


def _density(phi: np.ndarray, params: lbm.LBMParameters) -> np.ndarray:
    return 0.5 * (params.rho_liquid * (1.0 + phi) + params.rho_gas * (1.0 - phi))


def _dynamic_viscosity(phi: np.ndarray, params: lbm.LBMParameters) -> np.ndarray:
    return 0.5 * (
        params.dynamic_viscosity_liquid * (1.0 + phi)
        + params.dynamic_viscosity_gas * (1.0 - phi)
    )


def _force(
    phi: np.ndarray,
    pressure: np.ndarray,
    velocity: np.ndarray,
    mu: np.ndarray,
    params: lbm.LBMParameters,
) -> np.ndarray:
    rho = _density(phi, params)
    nu = _dynamic_viscosity(phi, params) / rho
    grad_rho = _gradient(rho)
    grad_phi = _gradient(phi)
    grad_mu = _gradient(mu)
    grad_u = _velocity_gradient(velocity)
    strain_twice = grad_u + np.swapaxes(grad_u, -1, -2)

    grad_norm_squared = np.sum(grad_phi * grad_phi, axis=-1)
    stress = np.zeros(phi.shape + (2, 2), dtype=np.float64)
    for i in range(2):
        for j in range(2):
            stress[..., i, j] = params.gradient_energy * (
                (grad_norm_squared if i == j else 0.0)
                - grad_phi[..., i] * grad_phi[..., j]
            )
    capillary = _tensor_divergence(stress)
    pressure_density = -pressure[..., None] * grad_rho
    viscous_density = nu[..., None] * np.einsum(
        "...ij,...j->...i", strain_twice, grad_rho
    )
    density_slope = 0.5 * (params.rho_liquid - params.rho_gas)
    diffusive_flux = density_slope * params.mobility * grad_mu
    diffusion_momentum = np.einsum("...j,...ij->...i", diffusive_flux, grad_u)
    gravity = rho[..., None] * np.asarray(params.gravity, dtype=np.float64)
    return capillary + pressure_density + viscous_density + diffusion_momentum + gravity


def _macros(state: lbm.LBMState, params: lbm.LBMParameters):
    ny, nx, directions = state.phase.shape
    phi = np.zeros((ny, nx), dtype=np.float64)
    pressure = np.zeros((ny, nx), dtype=np.float64)
    raw_velocity = np.zeros((ny, nx, 2), dtype=np.float64)
    for y in range(ny):
        for x in range(nx):
            for i in range(directions):
                phi[y, x] += float(state.phase[y, x, i])
                pressure[y, x] += CS2 * float(state.flow[y, x, i])
                cx, cy = VELOCITIES[i]
                raw_velocity[y, x, 0] += float(state.flow[y, x, i]) * cx
                raw_velocity[y, x, 1] += float(state.flow[y, x, i]) * cy
    if np.min(phi) < -1.0 or np.max(phi) > 1.0:
        raise ValueError("phase populations reconstruct phi outside [-1, 1]")
    mu = params.bulk_energy * phi * (
        phi * phi - 1.0
    ) - params.gradient_energy * _laplacian(phi)
    rho = _density(phi, params)
    if not np.isfinite(rho).all() or np.min(rho) <= 0.0:
        raise ArithmeticError("scalar mixture density must be positive and finite")
    velocity = raw_velocity.copy()
    for _ in range(params.force_max_iterations):
        force = _force(phi, pressure, velocity, mu, params)
        next_velocity = raw_velocity + force / (2.0 * rho[..., None])
        difference = float(np.max(np.abs(next_velocity - velocity)))
        scale = max(1.0, float(np.max(np.abs(next_velocity))))
        velocity = next_velocity
        if difference <= params.force_tolerance * scale:
            break
    else:
        raise ArithmeticError("scalar velocity/force fixed point did not converge")
    force = _force(phi, pressure, velocity, mu, params)
    return phi, pressure, velocity, mu, force


def _phase_free_energy_scalar(phi: np.ndarray, params: lbm.LBMParameters) -> float:
    """Independent scalar evaluation of the discrete functional for ``mu``."""
    order_parameter = np.asarray(phi, dtype=np.float64)
    lap = _laplacian(order_parameter)
    total = 0.0
    for y in range(order_parameter.shape[0]):
        for x in range(order_parameter.shape[1]):
            value = float(order_parameter[y, x])
            total += 0.25 * params.bulk_energy * (
                value * value - 1.0
            ) ** 2 - 0.5 * params.gradient_energy * value * float(lap[y, x])
    return total


def _project_phase_mass_scalar(
    values: np.ndarray,
    target_mass: float,
) -> tuple[np.ndarray, lbm.PhaseBoundsProjectionDiagnostics]:
    """Independent Python-loop KKT solve for the mass-constrained box map."""
    field = np.asarray(values, dtype=np.float64)
    count = int(field.size)
    if field.ndim != 2 or min(field.shape) < 4:
        raise ValueError("phase field must be a 2D periodic grid of at least 4x4")
    if not np.isfinite(field).all() or not np.isfinite(target_mass):
        raise ValueError("phase field and target mass must be finite")
    feasibility_tolerance = (
        32.0
        * np.finfo(np.float64).eps
        * max(1.0, float(count), abs(float(target_mass)))
    )
    if (
        target_mass < -count - feasibility_tolerance
        or target_mass > count + feasibility_tolerance
    ):
        raise ValueError("target phase mass is infeasible for bounds [-1,1]")
    target = float(np.clip(target_mass, -count, count))
    current_mass = sum(float(value) for value in field.flat)
    identity_mass_tolerance = (
        32.0 * np.finfo(np.float64).eps * max(1.0, float(count), abs(target))
    )
    if (
        float(np.min(field)) >= -1.0
        and float(np.max(field)) <= 1.0
        and abs(current_mass - target) <= identity_mass_tolerance
    ):
        return field.copy(), lbm.PhaseBoundsProjectionDiagnostics(
            mass_residual=float(current_mass - target)
        )
    margin = min(
        1e-12,
        max(0.0, (count - abs(target)) / (2.0 * count)),
    )
    lower, upper = -1.0 + margin, 1.0 - margin
    low_lambda = min(float(value) - upper for value in field.flat)
    high_lambda = max(float(value) - lower for value in field.flat)
    for _ in range(64):
        midpoint = 0.5 * (low_lambda + high_lambda)
        mass = sum(
            min(upper, max(lower, float(value) - midpoint)) for value in field.flat
        )
        if mass > target:
            low_lambda = midpoint
        else:
            high_lambda = midpoint
    multiplier = 0.5 * (low_lambda + high_lambda)
    projected = np.empty_like(field)
    for index, value in enumerate(field.flat):
        projected.flat[index] = min(upper, max(lower, float(value) - multiplier))
    difference = projected - field
    residual = float(sum(float(value) for value in projected.flat) - target)
    if abs(residual) > 1e-10 * max(1.0, abs(target)):
        raise ArithmeticError(
            f"scalar phase projection mass residual is too large: {residual:.3e}"
        )
    return projected, lbm.PhaseBoundsProjectionDiagnostics(
        applied=True,
        max_abs_change=float(np.max(np.abs(difference))),
        l1_change=float(sum(abs(float(value)) for value in difference.flat)),
        l2_change=float(np.sqrt(sum(float(value) ** 2 for value in difference.flat))),
        mass_residual=residual,
        iterations=64,
    )


def _periodic_flux_for_increment_scalar(
    increment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Direct-DFT reference for periodic face flux reconstruction."""
    field = np.asarray(increment, dtype=np.float64).copy()
    if field.ndim != 2 or min(field.shape) < 4 or not np.isfinite(field).all():
        raise ValueError(
            "scalar phase increment must be a finite 2D grid of at least 4x4"
        )
    ny, nx = field.shape
    count = ny * nx
    mean = sum(float(value) for value in field.flat) / count
    for y in range(ny):
        for x in range(nx):
            field[y, x] -= mean

    potential = np.zeros((ny, nx), dtype=np.complex128)
    for ky in range(ny):
        angle_y = 2.0 * np.pi * ky / ny
        for kx in range(nx):
            angle_x = 2.0 * np.pi * kx / nx
            eigenvalue = (
                4.0 * np.sin(angle_y / 2.0) ** 2 + 4.0 * np.sin(angle_x / 2.0) ** 2
            )
            if eigenvalue <= 1e-14:
                continue
            coefficient = 0.0j
            for y in range(ny):
                for x in range(nx):
                    angle = angle_y * y + angle_x * x
                    coefficient += float(field[y, x]) * np.exp(-1j * angle)
            coefficient /= count * eigenvalue
            for y in range(ny):
                for x in range(nx):
                    angle = angle_y * y + angle_x * x
                    potential[y, x] += coefficient * np.exp(1j * angle)
    real_potential = potential.real

    flux_x = np.zeros_like(field)
    flux_y = np.zeros_like(field)
    reconstructed = np.zeros_like(field)
    for y in range(ny):
        for x in range(nx):
            flux_x[y, x] = real_potential[y, (x + 1) % nx] - real_potential[y, x]
            flux_y[y, x] = real_potential[(y + 1) % ny, x] - real_potential[y, x]
    for y in range(ny):
        for x in range(nx):
            divergence = (
                flux_x[y, x]
                - flux_x[y, (x - 1) % nx]
                + flux_y[y, x]
                - flux_y[(y - 1) % ny, x]
            )
            reconstructed[y, x] = -divergence
    residual = float(
        max(
            abs(float(reconstructed[y, x] - field[y, x]))
            for y in range(ny)
            for x in range(nx)
        )
    )
    return field, flux_x, flux_y, residual


def _apply_phase_bounds_flux_correction_scalar(
    state: lbm.LBMState,
    params: lbm.LBMParameters,
) -> tuple[lbm.LBMState, lbm.PhaseBoundsProjectionDiagnostics]:
    """Independent loop-based mass, face-flux, and momentum correction."""
    ny, nx, _directions = state.phase.shape
    raw_phi = np.zeros((ny, nx), dtype=np.float64)
    raw_mass = 0.0
    for y in range(ny):
        for x in range(nx):
            raw_phi[y, x] = sum(float(state.phase[y, x, i]) for i in range(9))
            raw_mass += float(raw_phi[y, x])
    projected_phi, target_diagnostics = _project_phase_mass_scalar(raw_phi, raw_mass)
    if not target_diagnostics.applied:
        return state, target_diagnostics

    target_increment = projected_phi - raw_phi
    increment, flux_x, flux_y, flux_residual = _periodic_flux_for_increment_scalar(
        target_increment
    )
    corrected_phi = raw_phi + increment
    if float(np.min(corrected_phi)) < -1.0 or float(np.max(corrected_phi)) > 1.0:
        raise ArithmeticError("scalar flux correction failed to keep phase bounded")

    phase = state.phase.copy()
    for y in range(ny):
        for x in range(nx):
            for i in range(9):
                phase[y, x, i] += WEIGHTS[i] * float(increment[y, x])
            reconstructed = sum(float(phase[y, x, i]) for i in range(9))
            phase[y, x, 0] += float(corrected_phi[y, x]) - reconstructed

    bounded_state = lbm.LBMState(flow=state.flow.copy(), phase=phase, step=state.step)
    _phi_bounded, _pressure_bounded, velocity_bounded, _mu, _force = _macros(
        bounded_state, params
    )
    density_after = _density(corrected_phi, params)
    density_slope = 0.5 * (params.rho_liquid - params.rho_gas)
    # Define the physical momentum baseline from bounded phase and the
    # unchanged streamed flow populations. The raw phase can imply negative
    # mixture density, so it is not a valid hydrodynamic state for this step.
    momentum_target = density_after[..., None] * velocity_bounded
    for y in range(ny):
        for x in range(nx):
            x_next = (x + 1) % nx
            y_next = (y + 1) % ny
            x_prev = (x - 1) % nx
            y_prev = (y - 1) % ny
            for component in range(2):
                velocity_x_here = 0.5 * (
                    float(velocity_bounded[y, x, component])
                    + float(velocity_bounded[y, x_next, component])
                )
                velocity_x_prev = 0.5 * (
                    float(velocity_bounded[y, x_prev, component])
                    + float(velocity_bounded[y, x, component])
                )
                velocity_y_here = 0.5 * (
                    float(velocity_bounded[y, x, component])
                    + float(velocity_bounded[y_next, x, component])
                )
                velocity_y_prev = 0.5 * (
                    float(velocity_bounded[y_prev, x, component])
                    + float(velocity_bounded[y, x, component])
                )
                momentum_flux_x = density_slope * (
                    float(flux_x[y, x]) * velocity_x_here
                    - float(flux_x[y, x_prev]) * velocity_x_prev
                )
                momentum_flux_y = density_slope * (
                    float(flux_y[y, x]) * velocity_y_here
                    - float(flux_y[y_prev, x]) * velocity_y_prev
                )
                momentum_target[y, x, component] -= momentum_flux_x + momentum_flux_y
    target_velocity = momentum_target / density_after[..., None]

    flow = state.flow.copy()
    for _iteration in range(params.force_max_iterations):
        candidate = lbm.LBMState(flow=flow, phase=phase, step=state.step)
        _phi, _pressure, current_velocity, _mu, _force = _macros(candidate, params)
        velocity_delta = target_velocity - current_velocity
        max_delta = float(np.max(np.abs(velocity_delta)))
        scale = max(1.0, float(np.max(np.abs(target_velocity))))
        if max_delta <= params.force_tolerance * scale:
            break
        for y in range(ny):
            for x in range(nx):
                du_x = float(velocity_delta[y, x, 0])
                du_y = float(velocity_delta[y, x, 1])
                for i, (cx, cy) in enumerate(VELOCITIES):
                    flow[y, x, i] += WEIGHTS[i] * (cx * du_x + cy * du_y) / CS2
    else:
        raise ArithmeticError("scalar flux-corrected flow momentum did not converge")

    result = lbm.LBMState(flow=flow, phase=phase, step=state.step)
    actual_increment = np.sum(result.phase, axis=-1) - raw_phi
    diagnostics = lbm.PhaseBoundsProjectionDiagnostics(
        applied=True,
        max_abs_change=float(np.max(np.abs(actual_increment))),
        l1_change=float(sum(abs(float(value)) for value in actual_increment.flat)),
        l2_change=float(
            np.sqrt(sum(float(value) ** 2 for value in actual_increment.flat))
        ),
        mass_residual=float(
            sum(float(value) for value in np.sum(result.phase, axis=-1).flat) - raw_mass
        ),
        iterations=target_diagnostics.iterations,
        free_energy_change=(
            _phase_free_energy_scalar(np.sum(result.phase, axis=-1), params)
            - _phase_free_energy_scalar(raw_phi, params)
        ),
        flux_reconstruction_applied=True,
        max_abs_face_flux=float(
            max(
                max(abs(float(value)) for value in flux_x.flat),
                max(abs(float(value)) for value in flux_y.flat),
            )
        ),
        flux_reconstruction_residual=flux_residual,
        momentum_flux_correction_applied=bool(
            density_slope != 0.0 and (np.any(flux_x != 0.0) or np.any(flux_y != 0.0))
        ),
    )
    return result, diagnostics


def _derivative_fourth_order_scalar(
    field: np.ndarray,
    y: int,
    x: int,
    axis: int,
) -> float:
    ny, nx = field.shape
    if axis == 1:
        fm2 = float(field[y, (x - 2) % nx])
        fm1 = float(field[y, (x - 1) % nx])
        fp1 = float(field[y, (x + 1) % nx])
        fp2 = float(field[y, (x + 2) % nx])
    else:
        fm2 = float(field[(y - 2) % ny, x])
        fm1 = float(field[(y - 1) % ny, x])
        fp1 = float(field[(y + 1) % ny, x])
        fp2 = float(field[(y + 2) % ny, x])
    return (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / 12.0


def _profile_flux_scalar(
    phi: np.ndarray,
    params: lbm.LBMParameters,
    interface_width: float,
) -> np.ndarray:
    """Loop-based evaluation of the split profile and bulk-removal fluxes."""
    ny, nx = phi.shape
    lap = _laplacian(phi)
    chemical = np.empty_like(phi)
    gradient = np.empty(phi.shape + (2,), dtype=np.float64)
    gradient_norm = np.empty(phi.shape, dtype=np.float64)
    normal = np.zeros(phi.shape + (2,), dtype=np.float64)
    for y in range(ny):
        for x in range(nx):
            value = float(phi[y, x])
            chemical[y, x] = params.bulk_energy * value * (value * value - 1.0)
            chemical[y, x] -= params.gradient_energy * lap[y, x]
            gradient[y, x, 0] = _derivative_fourth_order_scalar(phi, y, x, 1)
            gradient[y, x, 1] = _derivative_fourth_order_scalar(phi, y, x, 0)
            norm = float(np.hypot(gradient[y, x, 0], gradient[y, x, 1]))
            gradient_norm[y, x] = norm
            if norm > 64.0 * np.finfo(np.float64).eps:
                normal[y, x] = gradient[y, x] / norm

    flux = np.zeros(phi.shape + (2,), dtype=np.float64)
    for y in range(ny):
        for x in range(nx):
            grad_mu_x = _derivative_fourth_order_scalar(chemical, y, x, 1)
            grad_mu_y = _derivative_fourth_order_scalar(chemical, y, x, 0)
            normal_mu = grad_mu_x * float(normal[y, x, 0]) + grad_mu_y * float(
                normal[y, x, 1]
            )
            profile_factor = (
                gradient_norm[y, x]
                - 2.0 * (1.0 - float(phi[y, x]) ** 2) / interface_width
            )
            for component in range(2):
                direction = float(normal[y, x, component])
                flux[y, x, component] = (
                    profile_factor * direction - params.mobility * normal_mu * direction
                )

    return flux


def _limited_profile_euler_scalar(
    phi: np.ndarray,
    params: lbm.LBMParameters,
    interface_width: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ny, nx = phi.shape
    flux = _profile_flux_scalar(phi, params, interface_width)
    face_x = np.zeros_like(phi)
    face_y = np.zeros_like(phi)
    for y in range(ny):
        for x in range(nx):
            face_x[y, x] = 0.5 * (
                float(flux[y, x, 0]) + float(flux[y, (x + 1) % nx, 0])
            )
            face_y[y, x] = 0.5 * (
                float(flux[y, x, 1]) + float(flux[(y + 1) % ny, x, 1])
            )

    allow_positive = np.ones_like(phi)
    allow_negative = np.ones_like(phi)
    for y in range(ny):
        for x in range(nx):
            outgoing = (
                float(face_x[y, x]),
                float(face_y[y, x]),
                -float(face_x[y, (x - 1) % nx]),
                -float(face_y[(y - 1) % ny, x]),
            )
            positive = sum(max(value, 0.0) for value in outgoing)
            negative = sum(min(value, 0.0) for value in outgoing)
            if positive > 0.0:
                allow_positive[y, x] = min(
                    1.0, max(0.0, (1.0 - float(phi[y, x])) / positive)
                )
            if negative < 0.0:
                allow_negative[y, x] = min(
                    1.0, max(0.0, (-1.0 - float(phi[y, x])) / negative)
                )

    limited_x = np.zeros_like(phi)
    limited_y = np.zeros_like(phi)
    for y in range(ny):
        for x in range(nx):
            next_x = (x + 1) % nx
            next_y = (y + 1) % ny
            qx = float(face_x[y, x])
            qy = float(face_y[y, x])
            if qx >= 0.0:
                ratio_x = min(
                    float(allow_positive[y, x]), float(allow_negative[y, next_x])
                )
            else:
                ratio_x = min(
                    float(allow_negative[y, x]), float(allow_positive[y, next_x])
                )
            if qy >= 0.0:
                ratio_y = min(
                    float(allow_positive[y, x]), float(allow_negative[next_y, x])
                )
            else:
                ratio_y = min(
                    float(allow_negative[y, x]), float(allow_positive[next_y, x])
                )
            limited_x[y, x] = qx * ratio_x
            limited_y[y, x] = qy * ratio_y

    corrected = np.empty_like(phi)
    for y in range(ny):
        for x in range(nx):
            corrected[y, x] = float(phi[y, x]) + (
                float(limited_x[y, x])
                - float(limited_x[y, (x - 1) % nx])
                + float(limited_y[y, x])
                - float(limited_y[(y - 1) % ny, x])
            )
    return corrected, limited_x, limited_y


def _advance_profile_flux_scalar(
    phi: np.ndarray,
    params: lbm.LBMParameters,
    interface_width: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first, flux_x0, flux_y0 = _limited_profile_euler_scalar(
        phi, params, interface_width
    )
    second_euler, flux_x1, flux_y1 = _limited_profile_euler_scalar(
        first, params, interface_width
    )
    second = 0.75 * phi + 0.25 * second_euler
    third_euler, flux_x2, flux_y2 = _limited_profile_euler_scalar(
        second, params, interface_width
    )
    corrected = (1.0 / 3.0) * phi + (2.0 / 3.0) * (third_euler)
    if not np.isfinite(corrected).all():
        raise ArithmeticError(
            "scalar profile/flux correction produced non-finite values"
        )
    effective_x = flux_x0 / 6.0 + flux_x1 / 6.0 + (2.0 / 3.0) * flux_x2
    effective_y = flux_y0 / 6.0 + flux_y1 / 6.0 + (2.0 / 3.0) * flux_y2
    return corrected, effective_x, effective_y


def _apply_profile_flux_correction_scalar(
    state: lbm.LBMState,
    params: lbm.LBMParameters,
) -> tuple[lbm.LBMState, lbm.ProfileFluxCorrectionDiagnostics]:
    width = params.profile_correction_width
    if width is None:
        return state, lbm.ProfileFluxCorrectionDiagnostics()
    ny, nx = state.phase.shape[:2]
    phi_before = np.zeros((ny, nx), dtype=np.float64)
    for y in range(ny):
        for x in range(nx):
            phi_before[y, x] = sum(float(state.phase[y, x, i]) for i in range(9))
    if float(np.min(phi_before)) < -1.0 or float(np.max(phi_before)) > 1.0:
        raise ValueError(
            "profile/flux correction requires a bounded post-stream phase field"
        )
    density_before = _density(phi_before, params)
    _phi_check, _pressure, velocity_before, _mu, _force = _macros(state, params)
    phi_after, correction_flux_x, correction_flux_y = _advance_profile_flux_scalar(
        phi_before, params, width
    )
    phase = state.phase.copy()
    for y in range(ny):
        for x in range(nx):
            change = float(phi_after[y, x] - phi_before[y, x])
            for i, weight in enumerate(WEIGHTS):
                phase[y, x, i] += weight * change
            reconstructed = sum(float(phase[y, x, i]) for i in range(9))
            phase[y, x, 0] += float(phi_after[y, x]) - reconstructed
    density_after = _density(phi_after, params)
    density_slope = 0.5 * (params.rho_liquid - params.rho_gas)
    momentum_target = density_before[..., None] * velocity_before
    for y in range(ny):
        for x in range(nx):
            next_x = (x + 1) % nx
            next_y = (y + 1) % ny
            previous_x = (x - 1) % nx
            previous_y = (y - 1) % ny
            for component in range(2):
                x_flux = (
                    density_slope
                    * float(correction_flux_x[y, x])
                    * 0.5
                    * (
                        float(velocity_before[y, x, component])
                        + float(velocity_before[y, next_x, component])
                    )
                )
                x_flux_previous = (
                    density_slope
                    * float(correction_flux_x[y, previous_x])
                    * 0.5
                    * (
                        float(velocity_before[y, previous_x, component])
                        + float(velocity_before[y, x, component])
                    )
                )
                y_flux = (
                    density_slope
                    * float(correction_flux_y[y, x])
                    * 0.5
                    * (
                        float(velocity_before[y, x, component])
                        + float(velocity_before[next_y, x, component])
                    )
                )
                y_flux_previous = (
                    density_slope
                    * float(correction_flux_y[previous_y, x])
                    * 0.5
                    * (
                        float(velocity_before[previous_y, x, component])
                        + float(velocity_before[y, x, component])
                    )
                )
                momentum_target[y, x, component] += (
                    x_flux - x_flux_previous + y_flux - y_flux_previous
                )
    target_velocity = momentum_target / density_after[..., None]
    flow = state.flow.copy()
    for _ in range(params.force_max_iterations):
        current = lbm.LBMState(flow=flow, phase=phase, step=state.step)
        (
            _phi_current,
            _pressure_current,
            velocity_current,
            _mu_current,
            _force_current,
        ) = _macros(current, params)
        velocity_delta = target_velocity - velocity_current
        scale = max(1.0, float(np.max(np.abs(target_velocity))))
        if float(np.max(np.abs(velocity_delta))) <= params.force_tolerance * scale:
            break
        for y in range(ny):
            for x in range(nx):
                for i, (cx, cy) in enumerate(VELOCITIES):
                    flow[y, x, i] += (
                        WEIGHTS[i]
                        * (
                            cx * float(velocity_delta[y, x, 0])
                            + cy * float(velocity_delta[y, x, 1])
                        )
                        / CS2
                    )
    else:
        raise ArithmeticError(
            "scalar profile/flux momentum correction did not converge"
        )
    result = lbm.LBMState(flow=flow, phase=phase, step=state.step)
    changes = phi_after - phi_before
    diagnostics = lbm.ProfileFluxCorrectionDiagnostics(
        applied=bool(np.any(changes != 0.0)),
        interface_width=float(width),
        max_abs_change=float(np.max(np.abs(changes))),
        l1_change=float(sum(abs(float(value)) for value in changes.flat)),
        mass_residual=float(
            sum(float(value) for value in phi_after.flat)
            - sum(float(value) for value in phi_before.flat)
        ),
        free_energy_change=(
            _phase_free_energy_scalar(phi_after, params)
            - _phase_free_energy_scalar(phi_before, params)
        ),
    )
    return result, diagnostics


def step(
    state: lbm.LBMState,
    params: lbm.LBMParameters = lbm.LBMParameters(),
    *,
    max_cells: int = 16,
) -> tuple[lbm.LBMState, lbm.LBMDiagnostics]:
    """Scalar collision and pull-stream implementation.

    The default 16-cell cap keeps this oracle focused on small-grid checks.
    A caller may explicitly raise ``max_cells`` for a large-grid
    implementation cross-check; that does not make the trajectory a physical
    validation result.
    """
    flow = np.asarray(state.flow, dtype=np.float64)
    phase = np.asarray(state.phase, dtype=np.float64)
    if flow.ndim != 3 or flow.shape[-1] != 9 or phase.shape != flow.shape:
        raise ValueError("flow and phase must both have shape (ny, nx, 9)")
    ny, nx = flow.shape[:2]
    if (
        isinstance(max_cells, (bool, np.bool_))
        or not isinstance(max_cells, (int, np.integer))
        or max_cells < 16
    ):
        raise ValueError("max_cells must be an integer of at least 16")
    max_cells = int(max_cells)
    if min(ny, nx) < 4 or ny * nx > max_cells:
        raise ValueError(
            f"independent D2Q9 reference is limited to at most {max_cells} cells"
        )
    if not np.isfinite(flow).all() or not np.isfinite(phase).all():
        raise ValueError("populations must be finite")

    phi, pressure, velocity, mu, force = _macros(state, params)
    speed = np.sqrt(np.sum(velocity * velocity, axis=-1))
    if float(np.max(speed)) / np.sqrt(CS2) > params.max_mach:
        raise ValueError("low-Mach limit exceeded")
    grad_pressure = _gradient(pressure)
    rho = _density(phi, params)
    nu = _dynamic_viscosity(phi, params) / rho
    grad_u = _velocity_gradient(velocity)
    strain_twice = grad_u + np.swapaxes(grad_u, -1, -2)
    viscous_force = _tensor_divergence(nu[..., None, None] * strain_twice)
    acceleration = -grad_pressure + viscous_force + force / rho[..., None]
    tau_flow = 0.5 + nu / CS2

    flow_post = np.zeros_like(flow)
    phase_post = np.zeros_like(phase)
    tau_h = params.tau_phase
    for y in range(ny):
        for x in range(nx):
            u_x = float(velocity[y, x, 0])
            u_y = float(velocity[y, x, 1])
            u2 = u_x * u_x + u_y * u_y
            force_res_x = float(force[y, x, 0] - grad_pressure[y, x, 0])
            force_res_y = float(force[y, x, 1] - grad_pressure[y, x, 1])
            force_dot_u = u_x * force_res_x + u_y * force_res_y
            for i in range(9):
                cx, cy = VELOCITIES[i]
                weight = WEIGHTS[i]
                cu = cx * u_x + cy * u_y
                flow_eq = weight * (
                    float(pressure[y, x]) / CS2
                    + cu / CS2
                    + cu * cu / (2.0 * CS2 * CS2)
                    - u2 / (2.0 * CS2)
                )
                phase_eq = (
                    float(phi[y, x])
                    + (weight - 1.0) * params.phase_coupling * float(mu[y, x])
                    - weight * float(phi[y, x]) * u2 / (2.0 * CS2)
                    if i == 0
                    else weight * params.phase_coupling * float(mu[y, x])
                    + weight
                    * float(phi[y, x])
                    * (cu / CS2 + cu * cu / (2.0 * CS2 * CS2) - u2 / (2.0 * CS2))
                )
                ca = cx * float(acceleration[y, x, 0]) + cy * float(
                    acceleration[y, x, 1]
                )
                phase_source = weight * float(phi[y, x]) * ca / CS2
                cf = cx * float(force[y, x, 0]) + cy * float(force[y, x, 1])
                cfr = cx * force_res_x + cy * force_res_y
                contraction = cu * cfr - CS2 * force_dot_u
                flow_source = (
                    weight / float(rho[y, x]) * (cf / CS2 + contraction / (CS2 * CS2))
                )
                local_tau_f = float(tau_flow[y, x])
                phase_post[y, x, i] = (
                    float(phase[y, x, i])
                    - (float(phase[y, x, i]) - phase_eq) / tau_h
                    + (1.0 - 0.5 / tau_h) * phase_source
                )
                flow_post[y, x, i] = (
                    float(flow[y, x, i])
                    - (float(flow[y, x, i]) - flow_eq) / local_tau_f
                    + (1.0 - 0.5 / local_tau_f) * flow_source
                )

    phase_new = np.zeros_like(phase)
    flow_new = np.zeros_like(flow)
    for y in range(ny):
        for x in range(nx):
            for i in range(9):
                cx, cy = VELOCITIES[i]
                source_y = (y - cy) % ny
                source_x = (x - cx) % nx
                phase_new[y, x, i] = phase_post[source_y, source_x, i]
                flow_new[y, x, i] = flow_post[source_y, source_x, i]

    projection = lbm.PhaseBoundsProjectionDiagnostics()
    profile_correction = lbm.ProfileFluxCorrectionDiagnostics()
    if params.profile_correction_width is not None:
        streamed_state = lbm.LBMState(
            flow=flow_new, phase=phase_new, step=state.step + 1
        )
        corrected_state, profile_correction = _apply_profile_flux_correction_scalar(
            streamed_state, params
        )
        flow_new = corrected_state.flow
        phase_new = corrected_state.phase

    if params.phase_bounds_policy == "mass_conservative_l2":
        raw_phi = np.zeros((ny, nx), dtype=np.float64)
        for y in range(ny):
            for x in range(nx):
                raw_phi[y, x] = sum(float(phase_new[y, x, i]) for i in range(9))
        raw_free_energy = _phase_free_energy_scalar(raw_phi, params)
        projected_phi, projection = _project_phase_mass_scalar(
            raw_phi, float(sum(float(value) for value in phi.flat))
        )
        for y in range(ny):
            for x in range(nx):
                correction = float(projected_phi[y, x] - raw_phi[y, x])
                for i in range(9):
                    phase_new[y, x, i] += WEIGHTS[i] * correction
                reconstructed = sum(float(phase_new[y, x, i]) for i in range(9))
                phase_new[y, x, 0] += float(projected_phi[y, x]) - reconstructed
        reconstructed_phi = np.zeros((ny, nx), dtype=np.float64)
        for y in range(ny):
            for x in range(nx):
                reconstructed_phi[y, x] = sum(
                    float(phase_new[y, x, i]) for i in range(9)
                )
        projection = lbm.PhaseBoundsProjectionDiagnostics(
            applied=projection.applied,
            max_abs_change=projection.max_abs_change,
            l1_change=projection.l1_change,
            l2_change=projection.l2_change,
            mass_residual=float(
                sum(float(value) for value in reconstructed_phi.flat)
                - sum(float(value) for value in phi.flat)
            ),
            iterations=projection.iterations,
            free_energy_change=(
                _phase_free_energy_scalar(reconstructed_phi, params) - raw_free_energy
                if projection.applied
                else 0.0
            ),
        )
    elif params.phase_bounds_policy == "mass_conservative_flux":
        streamed_state = lbm.LBMState(
            flow=flow_new, phase=phase_new, step=state.step + 1
        )
        corrected_state, projection = _apply_phase_bounds_flux_correction_scalar(
            streamed_state, params
        )
        flow_new = corrected_state.flow
        phase_new = corrected_state.phase

    result = lbm.LBMState(flow=flow_new, phase=phase_new, step=state.step + 1)
    phi_new, _, velocity_new, _, _ = _macros(result, params)
    if np.min(phi_new) < -1.0 or np.max(phi_new) > 1.0:
        raise ValueError("phase LBM left [-1, 1]")
    speed_new = np.sqrt(np.sum(velocity_new * velocity_new, axis=-1))
    max_speed = float(np.max(speed_new))
    max_mach = max_speed / np.sqrt(CS2)
    if max_mach > params.max_mach:
        raise ValueError("low-Mach limit exceeded after streaming")
    grad_ux = _gradient(velocity_new[..., 0])
    grad_uy = _gradient(velocity_new[..., 1])
    max_divergence = float(np.max(np.abs(grad_ux[..., 0] + grad_uy[..., 1])))
    order_before = float(sum(float(v) for v in phi.flat))
    order_after = float(sum(float(v) for v in phi_new.flat))
    if abs(order_after - order_before) > 1e-10 * max(1.0, abs(order_before)):
        raise ArithmeticError(
            "periodic D2Q9 phase streaming failed global conservation"
        )
    mixture_mass_before = float(sum(float(v) for v in rho.flat))
    rho_new = _density(phi_new, params)
    mixture_mass_after = float(sum(float(v) for v in rho_new.flat))
    if abs(mixture_mass_after - mixture_mass_before) > 1e-10 * max(
        1.0, abs(mixture_mass_before)
    ):
        raise ArithmeticError("periodic D2Q9 phase update changed total mixture mass")
    momentum_before = np.asarray(
        [
            sum(
                float(rho[y, x] * velocity[y, x, d])
                for y in range(ny)
                for x in range(nx)
            )
            for d in range(2)
        ]
    )
    momentum_after = np.asarray(
        [
            sum(
                float(rho_new[y, x] * velocity_new[y, x, d])
                for y in range(ny)
                for x in range(nx)
            )
            for d in range(2)
        ]
    )
    body_force_impulse = mixture_mass_before * np.asarray(
        params.gravity, dtype=np.float64
    )
    momentum_residual = momentum_after - momentum_before - body_force_impulse
    diagnostics = lbm.LBMDiagnostics(
        order_parameter_before=order_before,
        order_parameter_after=order_after,
        mixture_mass_before=mixture_mass_before,
        mixture_mass_after=mixture_mass_after,
        physical_momentum_before=(
            float(momentum_before[0]),
            float(momentum_before[1]),
        ),
        physical_momentum_after=(
            float(momentum_after[0]),
            float(momentum_after[1]),
        ),
        body_force_impulse=(
            float(body_force_impulse[0]),
            float(body_force_impulse[1]),
        ),
        momentum_balance_residual=(
            float(momentum_residual[0]),
            float(momentum_residual[1]),
        ),
        max_speed=max_speed,
        max_mach=max_mach,
        max_divergence=max_divergence,
        min_phi=float(np.min(phi_new)),
        max_phi=float(np.max(phi_new)),
        phase_bounds_projection_applied=projection.applied,
        phase_bounds_projection_max_abs_change=projection.max_abs_change,
        phase_bounds_projection_l1_change=projection.l1_change,
        phase_bounds_projection_l2_change=projection.l2_change,
        phase_bounds_projection_mass_residual=projection.mass_residual,
        phase_bounds_projection_iterations=projection.iterations,
        phase_bounds_projection_free_energy_change=projection.free_energy_change,
        phase_bounds_projection_flux_reconstruction_applied=(
            projection.flux_reconstruction_applied
        ),
        phase_bounds_projection_max_abs_face_flux=projection.max_abs_face_flux,
        phase_bounds_projection_flux_reconstruction_residual=(
            projection.flux_reconstruction_residual
        ),
        phase_bounds_projection_momentum_flux_correction_applied=(
            projection.momentum_flux_correction_applied
        ),
        profile_flux_correction_applied=profile_correction.applied,
        profile_flux_correction_width=profile_correction.interface_width,
        profile_flux_correction_max_abs_change=profile_correction.max_abs_change,
        profile_flux_correction_l1_change=profile_correction.l1_change,
        profile_flux_correction_mass_residual=profile_correction.mass_residual,
        profile_flux_correction_free_energy_change=profile_correction.free_energy_change,
    )
    return result, diagnostics
