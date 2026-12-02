"""Independent scalar-loop D2Q9 reference for the kinetic timestep."""
from __future__ import annotations

from dataclasses import replace
import numpy as np

import two_phase_lbm as lbm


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
WEIGHTS = (4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
           1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0)


def _neighbor(field: np.ndarray, y: int, x: int, direction: int, sign: int = 1) -> float:
    cx, cy = VELOCITIES[direction]
    return float(field[(y + sign * cy) % field.shape[0], (x + sign * cx) % field.shape[1]])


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
                result[y, x] += WEIGHTS[i] * (_neighbor(field, y, x, i) - float(field[y, x]))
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
                (grad_norm_squared if i == j else 0.0) - grad_phi[..., i] * grad_phi[..., j]
            )
    capillary = _tensor_divergence(stress)
    pressure_density = -pressure[..., None] * grad_rho
    viscous_density = nu[..., None] * np.einsum("...ij,...j->...i", strain_twice, grad_rho)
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
    mu = params.bulk_energy * phi * (phi * phi - 1.0) - params.gradient_energy * _laplacian(phi)
    rho = _density(phi, params)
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
            total += (
                0.25 * params.bulk_energy * (value * value - 1.0) ** 2
                - 0.5 * params.gradient_energy * value * float(lap[y, x])
            )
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
    feasibility_tolerance = 32.0 * np.finfo(np.float64).eps * max(
        1.0, float(count), abs(float(target_mass))
    )
    if (
        target_mass < -count - feasibility_tolerance
        or target_mass > count + feasibility_tolerance
    ):
        raise ValueError("target phase mass is infeasible for bounds [-1,1]")
    target = float(np.clip(target_mass, -count, count))
    current_mass = sum(float(value) for value in field.flat)
    identity_mass_tolerance = 32.0 * np.finfo(np.float64).eps * max(
        1.0, float(count), abs(target)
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
            min(upper, max(lower, float(value) - midpoint))
            for value in field.flat
        )
        if mass > target:
            low_lambda = midpoint
        else:
            high_lambda = midpoint
    multiplier = 0.5 * (low_lambda + high_lambda)
    projected = np.empty_like(field)
    for index, value in enumerate(field.flat):
        projected.flat[index] = min(
            upper, max(lower, float(value) - multiplier)
        )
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
                    if i == 0 else
                    weight * params.phase_coupling * float(mu[y, x])
                    + weight * float(phi[y, x]) * (
                        cu / CS2 + cu * cu / (2.0 * CS2 * CS2) - u2 / (2.0 * CS2)
                    )
                )
                ca = cx * float(acceleration[y, x, 0]) + cy * float(acceleration[y, x, 1])
                phase_source = weight * float(phi[y, x]) * ca / CS2
                cf = cx * float(force[y, x, 0]) + cy * float(force[y, x, 1])
                cfr = cx * force_res_x + cy * force_res_y
                contraction = cu * cfr - CS2 * force_dot_u
                flow_source = weight / float(rho[y, x]) * (
                    cf / CS2 + contraction / (CS2 * CS2)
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
                _phase_free_energy_scalar(reconstructed_phi, params)
                - raw_free_energy
                if projection.applied
                else 0.0
            ),
        )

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
        raise ArithmeticError("periodic D2Q9 phase streaming failed global conservation")
    mixture_mass_before = float(sum(float(v) for v in rho.flat))
    rho_new = _density(phi_new, params)
    mixture_mass_after = float(sum(float(v) for v in rho_new.flat))
    if abs(mixture_mass_after - mixture_mass_before) > 1e-10 * max(1.0, abs(mixture_mass_before)):
        raise ArithmeticError("periodic D2Q9 phase update changed total mixture mass")
    momentum_before = np.asarray(
        [
            sum(float(rho[y, x] * velocity[y, x, d]) for y in range(ny) for x in range(nx))
            for d in range(2)
        ]
    )
    momentum_after = np.asarray(
        [
            sum(float(rho_new[y, x] * velocity_new[y, x, d]) for y in range(ny) for x in range(nx))
            for d in range(2)
        ]
    )
    body_force_impulse = mixture_mass_before * np.asarray(params.gravity, dtype=np.float64)
    momentum_residual = momentum_after - momentum_before - body_force_impulse
    diagnostics = lbm.LBMDiagnostics(
        order_parameter_before=order_before,
        order_parameter_after=order_after,
        mixture_mass_before=mixture_mass_before,
        mixture_mass_after=mixture_mass_after,
        physical_momentum_before=tuple(float(value) for value in momentum_before),
        physical_momentum_after=tuple(float(value) for value in momentum_after),
        body_force_impulse=tuple(float(value) for value in body_force_impulse),
        momentum_balance_residual=tuple(float(value) for value in momentum_residual),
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
        phase_bounds_projection_free_energy_change=projection.free_energy_change,
    )
    return result, diagnostics
