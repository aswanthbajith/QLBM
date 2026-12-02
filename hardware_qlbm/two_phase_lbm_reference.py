"""Independent scalar-loop D2Q9 reference for the kinetic timestep."""
from __future__ import annotations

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
    mu = params.bulk_energy * phi * (phi * phi - 1.0) - params.gradient_energy * _laplacian(phi)
    grad_mu = _gradient(mu)
    force = -phi[..., None] * grad_mu
    for y in range(ny):
        for x in range(nx):
            force[y, x, 0] += params.density * params.gravity[0]
            force[y, x, 1] += params.density * params.gravity[1]
    velocity = raw_velocity + force / (2.0 * params.density)
    return phi, pressure, velocity, mu, force


def step(
    state: lbm.LBMState,
    params: lbm.LBMParameters = lbm.LBMParameters(),
) -> tuple[lbm.LBMState, lbm.LBMDiagnostics]:
    """Scalar collision and pull-stream implementation, capped at 16 cells."""
    flow = np.asarray(state.flow, dtype=np.float64)
    phase = np.asarray(state.phase, dtype=np.float64)
    if flow.ndim != 3 or flow.shape[-1] != 9 or phase.shape != flow.shape:
        raise ValueError("flow and phase must both have shape (ny, nx, 9)")
    ny, nx = flow.shape[:2]
    if min(ny, nx) < 4 or ny * nx > 16:
        raise ValueError("independent D2Q9 reference is limited to 4x4 or smaller grids")
    if not np.isfinite(flow).all() or not np.isfinite(phase).all():
        raise ValueError("populations must be finite")

    phi, pressure, velocity, mu, force = _macros(state, params)
    if np.min(phi) < -1.0 or np.max(phi) > 1.0:
        raise ValueError("phase populations reconstruct phi outside [-1, 1]")
    speed = np.sqrt(np.sum(velocity * velocity, axis=-1))
    if float(np.max(speed)) / np.sqrt(CS2) > params.max_mach:
        raise ValueError("low-Mach limit exceeded")
    grad_pressure = _gradient(pressure)
    acceleration = -grad_pressure / params.density + force / params.density
    acceleration[..., 0] += params.kinematic_viscosity * _laplacian(velocity[..., 0])
    acceleration[..., 1] += params.kinematic_viscosity * _laplacian(velocity[..., 1])

    flow_post = np.zeros_like(flow)
    phase_post = np.zeros_like(phase)
    tau_f = params.tau_flow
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
                flow_source = weight / params.density * (
                    cf / CS2 + contraction / (CS2 * CS2)
                )
                phase_post[y, x, i] = (
                    float(phase[y, x, i])
                    - (float(phase[y, x, i]) - phase_eq) / tau_h
                    + (1.0 - 0.5 / tau_h) * phase_source
                )
                flow_post[y, x, i] = (
                    float(flow[y, x, i])
                    - (float(flow[y, x, i]) - flow_eq) / tau_f
                    + (1.0 - 0.5 / tau_f) * flow_source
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

    result = lbm.LBMState(flow=flow_new, phase=phase_new, step=state.step + 1)
    phi_new, _, velocity_new, _, _ = _macros(result, params)
    if np.min(phi_new) < -1.0 or np.max(phi_new) > 1.0:
        raise ValueError("phase LBM left [-1, 1]")
    max_speed = float(np.max(np.sqrt(np.sum(velocity_new * velocity_new, axis=-1))))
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
    diagnostics = lbm.LBMDiagnostics(
        order_parameter_before=order_before,
        order_parameter_after=order_after,
        mixture_mass=float(params.density * nx * ny),
        max_speed=max_speed,
        max_mach=max_mach,
        max_divergence=max_divergence,
        min_phi=float(np.min(phi_new)),
        max_phi=float(np.max(phi_new)),
    )
    return result, diagnostics
