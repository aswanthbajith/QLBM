"""Two-distribution D2Q9 phase-field lattice-Boltzmann solver.

This is a low-Mach, periodic, variable-density/viscosity BGK kinetic backend
for the NSCH model. It uses one pressure distribution and one Cahn--Hilliard
order-parameter distribution. High-density-ratio stability has not been
established. It is classically simulated; quantum state preparation,
signed-population measurement, and circuit streaming are not implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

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
W = np.asarray(
    (4.0 / 9.0, *(1.0 / 9.0 for _ in range(4)), *(1.0 / 36.0 for _ in range(4)))
)


@dataclass(frozen=True)
class LBMParameters:
    """Material properties, free-energy coefficients, and stability policies."""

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
    phase_bounds_policy: str = "reject"
    profile_correction_width: float | None = None

    def __post_init__(self) -> None:
        """Reject invalid physical parameters and incompatible correction modes."""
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
            raise ValueError(
                "density, transport, free-energy and Mach parameters must be positive"
            )
        if len(self.gravity) != 2 or not np.isfinite(self.gravity).all():
            raise ValueError("gravity must contain two finite components")
        if self.force_max_iterations < 1:
            raise ValueError("force_max_iterations must be positive")
        if self.phase_bounds_policy not in (
            "reject",
            "mass_conservative_l2",
            "mass_conservative_flux",
        ):
            raise ValueError(
                "phase_bounds_policy must be 'reject', 'mass_conservative_l2', "
                "or 'mass_conservative_flux'"
            )
        if self.profile_correction_width is not None and (
            isinstance(self.profile_correction_width, (bool, np.bool_))
            or not np.isfinite(self.profile_correction_width)
            or self.profile_correction_width <= 0.0
        ):
            raise ValueError("profile_correction_width must be positive or None")
        if (
            self.profile_correction_width is not None
            and self.phase_bounds_policy != "reject"
        ):
            raise ValueError(
                "profile/flux correction and global phase projection are separate policies"
            )

    def density(self, phi: np.ndarray) -> np.ndarray:
        """Return the density blended linearly by order parameter."""
        return 0.5 * (self.rho_liquid * (1.0 + phi) + self.rho_gas * (1.0 - phi))

    def dynamic_viscosity(self, phi: np.ndarray) -> np.ndarray:
        """Return the dynamic viscosity blended linearly by order parameter."""
        return 0.5 * (
            self.dynamic_viscosity_liquid * (1.0 + phi)
            + self.dynamic_viscosity_gas * (1.0 - phi)
        )

    def kinematic_viscosity(self, phi: np.ndarray) -> np.ndarray:
        """Return dynamic viscosity divided by local density."""
        return self.dynamic_viscosity(phi) / self.density(phi)

    @property
    def tau_phase(self) -> float:
        """Return the BGK relaxation time for the phase distribution."""
        return 0.5 + self.mobility / (self.phase_coupling * CS2)

    def tau_flow(self, phi: np.ndarray) -> np.ndarray:
        """Return the spatially varying BGK relaxation time for flow."""
        return 0.5 + self.kinematic_viscosity(phi) / CS2


@dataclass(frozen=True)
class LBMState:
    """Hydrodynamic pressure and order-parameter distributions, each (..., 9)."""

    flow: np.ndarray
    phase: np.ndarray
    step: int = 0


@dataclass(frozen=True)
class PhaseBoundsProjectionDiagnostics:
    """Diagnostics for the optional global mass-constrained phase projection."""

    applied: bool = False
    max_abs_change: float = 0.0
    l1_change: float = 0.0
    l2_change: float = 0.0
    mass_residual: float = 0.0
    iterations: int = 0
    free_energy_change: float = 0.0
    flux_reconstruction_applied: bool = False
    max_abs_face_flux: float = 0.0
    flux_reconstruction_residual: float = 0.0
    momentum_flux_correction_applied: bool = False


@dataclass(frozen=True)
class ProfileFluxCorrectionDiagnostics:
    """Diagnostics for the split local interface-profile/flux correction."""

    applied: bool = False
    interface_width: float | None = None
    max_abs_change: float = 0.0
    l1_change: float = 0.0
    mass_residual: float = 0.0
    free_energy_change: float = 0.0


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
    phase_bounds_projection_applied: bool = False
    phase_bounds_projection_max_abs_change: float = 0.0
    phase_bounds_projection_l1_change: float = 0.0
    phase_bounds_projection_l2_change: float = 0.0
    phase_bounds_projection_mass_residual: float = 0.0
    phase_bounds_projection_iterations: int = 0
    phase_bounds_projection_free_energy_change: float = 0.0
    phase_bounds_projection_flux_reconstruction_applied: bool = False
    phase_bounds_projection_max_abs_face_flux: float = 0.0
    phase_bounds_projection_flux_reconstruction_residual: float = 0.0
    phase_bounds_projection_momentum_flux_correction_applied: bool = False
    profile_flux_correction_applied: bool = False
    profile_flux_correction_width: float | None = None
    profile_flux_correction_max_abs_change: float = 0.0
    profile_flux_correction_l1_change: float = 0.0
    profile_flux_correction_mass_residual: float = 0.0
    profile_flux_correction_free_energy_change: float = 0.0


@dataclass(frozen=True)
class CapillaryPressureDiagnostics:
    """Residual measures for periodic capillary-pressure balancing."""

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


def project_phase_field_mass_conservatively(
    phi: np.ndarray,
    target_mass: float,
    *,
    iterations: int = 64,
) -> tuple[np.ndarray, PhaseBoundsProjectionDiagnostics]:
    """Project a phase field into the bounded set at fixed global sum.

    This is the unique Euclidean projection onto the pointwise box and fixed
    mass hyperplane. An adaptive inward roundoff margin of at most ``1e-12``
    is used when feasible. The KKT form is
    ``phi_projected = clip(phi - lambda, lower, upper)`` with one global
    ``lambda`` chosen so the projected sum equals ``target_mass``. The
    operation is nonlocal and classical; it is an optional post-stream
    stabilization, not a local LBM collision or a physical flux.
    """
    values = np.asarray(phi, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 4:
        raise ValueError("phase field must be a 2D periodic grid of at least 4x4")
    if not np.isfinite(values).all() or not np.isfinite(target_mass):
        raise ValueError("phase field and target mass must be finite")
    if (
        isinstance(iterations, (bool, np.bool_))
        or not isinstance(iterations, (int, np.integer))
        or iterations < 1
    ):
        raise ValueError("projection iterations must be a positive integer")
    iterations = int(iterations)

    cell_count = values.size
    feasibility_tolerance = (
        32.0
        * np.finfo(np.float64).eps
        * max(1.0, float(cell_count), abs(float(target_mass)))
    )
    if (
        target_mass < -cell_count - feasibility_tolerance
        or target_mass > cell_count + feasibility_tolerance
    ):
        raise ValueError("target phase mass is infeasible for bounds [-1,1]")
    target = float(np.clip(target_mass, -cell_count, cell_count))

    current_mass = float(np.sum(values))
    identity_mass_tolerance = (
        32.0 * np.finfo(np.float64).eps * max(1.0, float(cell_count), abs(target))
    )
    if (
        np.min(values) >= -1.0
        and np.max(values) <= 1.0
        and abs(current_mass - target) <= identity_mass_tolerance
    ):
        projected = values.copy()
        return projected, PhaseBoundsProjectionDiagnostics(
            mass_residual=float(np.sum(projected) - target)
        )

    # Leave a roundoff-sized interior margin when the target average allows
    # it. The adaptive margin keeps the constrained set feasible near pure
    # single-phase states.
    margin = min(
        1e-12,
        max(0.0, (cell_count - abs(target)) / (2.0 * cell_count)),
    )
    lower = -1.0 + margin
    upper = 1.0 - margin
    low_lambda = float(np.min(values - upper))
    high_lambda = float(np.max(values - lower))
    for _ in range(iterations):
        midpoint = 0.5 * (low_lambda + high_lambda)
        mass = float(np.sum(np.clip(values - midpoint, lower, upper)))
        if mass > target:
            low_lambda = midpoint
        else:
            high_lambda = midpoint
    projected = np.clip(values - 0.5 * (low_lambda + high_lambda), lower, upper)
    difference = projected - values
    residual = float(np.sum(projected) - target)
    if abs(residual) > 1e-10 * max(1.0, abs(target)):
        raise ArithmeticError(
            f"mass-constrained phase projection residual is too large: {residual:.3e}"
        )
    return projected, PhaseBoundsProjectionDiagnostics(
        applied=True,
        max_abs_change=float(np.max(np.abs(difference))),
        l1_change=float(np.sum(np.abs(difference))),
        l2_change=float(np.linalg.norm(difference)),
        mass_residual=residual,
        iterations=iterations,
    )


def project_state_phase_mass_conservatively(
    state: LBMState,
    target_mass: float,
) -> tuple[LBMState, PhaseBoundsProjectionDiagnostics]:
    """Apply the global phase projection and re-anchor D2Q9 populations.

    The correction is spread with D2Q9 weights, whose zeroth moment is one
    and first moment is zero. A final rest-population roundoff adjustment makes
    the reconstructed scalar field agree with the projected one.
    """
    _validate_state(state)
    raw_phi = np.sum(state.phase, axis=-1)
    projected_phi, diagnostics = project_phase_field_mass_conservatively(
        raw_phi, target_mass
    )
    if not diagnostics.applied:
        return state, diagnostics

    correction = projected_phi - raw_phi
    phase = state.phase.copy()
    phase += W[None, None, :] * correction[..., None]
    reconstructed = np.sum(phase, axis=-1)
    phase[..., 0] += projected_phi - reconstructed
    reconstructed = np.sum(phase, axis=-1)
    if np.min(reconstructed) < -1.0 or np.max(reconstructed) > 1.0:
        raise ArithmeticError("population re-anchoring failed to enforce phase bounds")
    residual = float(np.sum(reconstructed) - target_mass)
    diagnostics = PhaseBoundsProjectionDiagnostics(
        applied=True,
        max_abs_change=diagnostics.max_abs_change,
        l1_change=diagnostics.l1_change,
        l2_change=diagnostics.l2_change,
        mass_residual=residual,
        iterations=diagnostics.iterations,
    )
    return LBMState(state.flow, phase, state.step), diagnostics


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
    """Evaluate the discrete Cahn-Hilliard chemical potential."""
    return params.bulk_energy * phi * (
        phi * phi - 1.0
    ) - params.gradient_energy * laplacian(phi)


def phase_free_energy(phi: np.ndarray, params: LBMParameters) -> float:
    """Discrete free energy whose variational derivative is ``chemical_potential``.

    The square-gradient contribution is written as ``-phi*L(phi)/2`` for the
    symmetric periodic D2Q9 Laplacian ``L``. This avoids substituting the
    continuum identity ``|grad(phi)|^2 = -phi*laplacian(phi)`` when the two
    lattice stencils do not satisfy that identity exactly.
    """
    order_parameter = np.asarray(phi, dtype=np.float64)
    if order_parameter.ndim != 2 or min(order_parameter.shape) < 4:
        raise ValueError("phi must be a two-dimensional periodic grid of at least 4x4")
    if not np.isfinite(order_parameter).all():
        raise ValueError("phi must contain only finite values")
    bulk = 0.25 * params.bulk_energy * (order_parameter * order_parameter - 1.0) ** 2
    gradient = (
        -0.5 * params.gradient_energy * order_parameter * laplacian(order_parameter)
    )
    return float(np.sum(bulk + gradient))


def _central_derivative_fourth_order(field: np.ndarray, axis: int) -> np.ndarray:
    """Periodic fourth-order centered derivative for the split phase source."""
    return (
        np.roll(field, 2, axis=axis)
        - 8.0 * np.roll(field, 1, axis=axis)
        + 8.0 * np.roll(field, -1, axis=axis)
        - np.roll(field, -2, axis=axis)
    ) / 12.0


def _central_gradient_fourth_order(field: np.ndarray) -> np.ndarray:
    return np.stack(
        (
            _central_derivative_fourth_order(field, axis=1),
            _central_derivative_fourth_order(field, axis=0),
        ),
        axis=-1,
    )


def _profile_flux(
    phi: np.ndarray,
    params: LBMParameters,
    interface_width: float,
) -> np.ndarray:
    """Return the profile-restoring plus bulk-diffusion-removal flux.

    This is the second, finite-difference substep in the profile/flux-corrected
    phase-field method. The first substep remains the D2Q9 Cahn--Hilliard BGK
    update. The flux will be converted to conservative periodic face transfers
    by ``_limited_profile_flux_euler``.
    """
    grad_phi = _central_gradient_fourth_order(phi)
    grad_norm = np.sqrt(np.sum(grad_phi * grad_phi, axis=-1))
    normal = np.zeros_like(grad_phi)
    active = grad_norm > 64.0 * np.finfo(np.float64).eps
    normal[active] = grad_phi[active] / grad_norm[active][:, None]

    profile_flux = (grad_norm - 2.0 * (1.0 - phi * phi) / interface_width)[
        ..., None
    ] * normal
    grad_mu = _central_gradient_fourth_order(chemical_potential(phi, params))
    normal_mu = np.sum(grad_mu * normal, axis=-1)
    bulk_removal_flux = -params.mobility * normal_mu[..., None] * normal
    return profile_flux + bulk_removal_flux


def _limited_profile_flux_euler(
    phi: np.ndarray,
    params: LBMParameters,
    interface_width: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Take a conservative, locally bound-preserving finite-volume substep.

    A centered face flux is limited by the receiving and donating cells' local
    available phase capacity. Every limited transfer is applied with equal and
    opposite signs to its two cells, so the substep preserves total phase mass.
    """
    flux = _profile_flux(phi, params, interface_width)
    face_x = 0.5 * (flux[..., 0] + np.roll(flux[..., 0], -1, axis=1))
    face_y = 0.5 * (flux[..., 1] + np.roll(flux[..., 1], -1, axis=0))
    positive = np.zeros_like(phi)
    negative = np.zeros_like(phi)
    for face, axis in ((face_x, 1), (face_y, 0)):
        contribution_at_next_cell = -np.roll(face, 1, axis=axis)
        positive += np.maximum(face, 0.0) + np.maximum(contribution_at_next_cell, 0.0)
        negative += np.minimum(face, 0.0) + np.minimum(contribution_at_next_cell, 0.0)

    allow_positive = np.ones_like(phi)
    positive_active = positive > 0.0
    allow_positive[positive_active] = np.minimum(
        1.0,
        np.maximum(0.0, (1.0 - phi[positive_active]) / positive[positive_active]),
    )
    allow_negative = np.ones_like(phi)
    negative_active = negative < 0.0
    allow_negative[negative_active] = np.minimum(
        1.0,
        np.maximum(0.0, (-1.0 - phi[negative_active]) / negative[negative_active]),
    )

    limited_faces: list[np.ndarray] = []
    for face, axis in ((face_x, 1), (face_y, 0)):
        positive_at_next = np.roll(allow_positive, -1, axis=axis)
        negative_at_next = np.roll(allow_negative, -1, axis=axis)
        limiter = np.where(
            face >= 0.0,
            np.minimum(allow_positive, negative_at_next),
            np.minimum(allow_negative, positive_at_next),
        )
        limited_faces.append(face * limiter)
    limited_x, limited_y = limited_faces
    corrected = phi + (
        limited_x
        - np.roll(limited_x, 1, axis=1)
        + limited_y
        - np.roll(limited_y, 1, axis=0)
    )
    return corrected, limited_x, limited_y


def _advance_profile_flux_correction(
    phi: np.ndarray,
    params: LBMParameters,
    interface_width: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance the correction equation with a limited SSP-RK3 split step."""
    first, flux_x0, flux_y0 = _limited_profile_flux_euler(phi, params, interface_width)
    second_euler, flux_x1, flux_y1 = _limited_profile_flux_euler(
        first, params, interface_width
    )
    second = 0.75 * phi + 0.25 * second_euler
    third_euler, flux_x2, flux_y2 = _limited_profile_flux_euler(
        second, params, interface_width
    )
    corrected = (1.0 / 3.0) * phi + (2.0 / 3.0) * (third_euler)
    if not np.isfinite(corrected).all():
        raise ArithmeticError(
            "profile/flux correction produced non-finite phase values"
        )
    effective_flux_x = flux_x0 / 6.0 + flux_x1 / 6.0 + (2.0 / 3.0) * flux_x2
    effective_flux_y = flux_y0 / 6.0 + flux_y1 / 6.0 + (2.0 / 3.0) * flux_y2
    return corrected, effective_flux_x, effective_flux_y


def apply_profile_flux_correction(
    state: LBMState,
    params: LBMParameters,
) -> tuple[LBMState, ProfileFluxCorrectionDiagnostics]:
    """Apply the optional local split phase correction to a streamed state.

    The correction is a classical finite-difference source applied after
    streaming. It changes the phase zeroth moment while preserving each
    cell's phase-population first moment through an isotropic D2Q9 increment.
    The face-flux limiter preserves bounds and global phase mass locally during
    the correction substep. It cannot repair an already out-of-bounds result
    from the preceding kinetic step and is not the optional global projection.
    """
    _validate_state(state)
    width = params.profile_correction_width
    if width is None:
        return state, ProfileFluxCorrectionDiagnostics()
    phi_before = np.sum(state.phase, axis=-1)
    if np.min(phi_before) < -1.0 or np.max(phi_before) > 1.0:
        raise ValueError(
            "profile/flux correction requires a bounded post-stream phase field"
        )
    density_before = params.density(phi_before)
    _phi_check, _pressure, velocity_before, _mu, _force = macros(state, params)
    phi_after, correction_flux_x, correction_flux_y = _advance_profile_flux_correction(
        phi_before, params, width
    )
    change = phi_after - phi_before
    phase = state.phase.copy()
    phase += change[..., None] * W
    # Put only the roundoff residual in the rest population so sum_i h_i is
    # exactly the requested corrected order parameter in each cell.
    phase[..., 0] += phi_after - np.sum(phase, axis=-1)
    density_after = params.density(phi_after)
    density_slope = 0.5 * (params.rho_liquid - params.rho_gas)
    momentum_target = density_before[..., None] * velocity_before
    for component in range(2):
        x_face_velocity = 0.5 * (
            velocity_before[..., component]
            + np.roll(velocity_before[..., component], -1, axis=1)
        )
        y_face_velocity = 0.5 * (
            velocity_before[..., component]
            + np.roll(velocity_before[..., component], -1, axis=0)
        )
        x_momentum_flux = density_slope * correction_flux_x * x_face_velocity
        y_momentum_flux = density_slope * correction_flux_y * y_face_velocity
        momentum_target[..., component] += (
            x_momentum_flux
            - np.roll(x_momentum_flux, 1, axis=1)
            + y_momentum_flux
            - np.roll(y_momentum_flux, 1, axis=0)
        )
    target_velocity = momentum_target / density_after[..., None]
    flow = state.flow.copy()
    for _ in range(params.force_max_iterations):
        current = LBMState(flow=flow, phase=phase, step=state.step)
        _phi_current, _p_current, velocity_current, _mu_current, _force_current = (
            macros(current, params)
        )
        velocity_delta = target_velocity - velocity_current
        scale = max(1.0, float(np.max(np.abs(target_velocity))))
        if float(np.max(np.abs(velocity_delta))) <= params.force_tolerance * scale:
            break
        flow += np.einsum("...d,id->...i", velocity_delta, C) * W / CS2
    else:
        raise ArithmeticError("profile/flux momentum correction did not converge")
    result = LBMState(flow=flow, phase=phase, step=state.step)
    diagnostics = ProfileFluxCorrectionDiagnostics(
        applied=bool(np.any(change != 0.0)),
        interface_width=float(width),
        max_abs_change=float(np.max(np.abs(change))),
        l1_change=float(np.sum(np.abs(change))),
        mass_residual=float(np.sum(phi_after) - np.sum(phi_before)),
        free_energy_change=phase_free_energy(phi_after, params)
        - phase_free_energy(phi_before, params),
    )
    return result, diagnostics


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
        raise ValueError(
            "phi and transformed pressure must be finite and phi in [-1, 1]"
        )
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
    result[..., 1:] = W[1:] * params.phase_coupling * mu[..., None] + W[1:] * phi[
        ..., None
    ] * (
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
    double_contraction = (
        cu * cu_residual_force - CS2 * velocity_residual_force[..., None]
    )
    inverse_density = 1.0 / np.asarray(density, dtype=np.float64)
    return (
        W
        * inverse_density[..., None]
        * (cu_force / CS2 + double_contraction / (CS2 * CS2))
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
    if (
        not np.isfinite(order_parameter).all()
        or np.min(order_parameter) < -1.0
        or np.max(order_parameter) > 1.0
    ):
        raise ValueError("phi must be finite and lie in [-1, 1]")
    if not np.allclose(params.gravity, (0.0, 0.0), rtol=0.0, atol=1e-14):
        raise ValueError(
            "periodic capillary pressure balance requires zero body acceleration"
        )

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
        symbol_x * np.fft.fft2(force[..., 0]) + symbol_y * np.fft.fft2(force[..., 1])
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
                gradient(vector[..., 0])[..., 0] + gradient(vector[..., 1])[..., 1]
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
            direction = (
                residual + (next_norm_squared / residual_norm_squared) * direction
            )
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


def macros(
    state: LBMState, params: LBMParameters
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _periodic_flux_for_phase_increment(
    increment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Find periodic face fluxes whose divergence gives a zero-mean increment.

    The face flux is the minimum-norm gradient solution of the periodic
    nearest-neighbor Poisson equation. It is local in its conservative update,
    while solving the potential is a global classical operation.
    """
    values = np.asarray(increment, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 4 or not np.isfinite(values).all():
        raise ValueError("phase increment must be a finite 2D grid of at least 4x4")
    values = values - float(np.mean(values))
    ny, nx = values.shape
    ky = 2.0 * np.pi * np.fft.fftfreq(ny)
    kx = 2.0 * np.pi * np.fft.fftfreq(nx)
    eigenvalues = (
        4.0 * np.sin(ky[:, None] / 2.0) ** 2 + 4.0 * np.sin(kx[None, :] / 2.0) ** 2
    )
    increment_spectrum = np.fft.fft2(values)
    potential_spectrum = np.zeros_like(increment_spectrum)
    resolvable = eigenvalues > 1e-14
    potential_spectrum[resolvable] = (
        increment_spectrum[resolvable] / eigenvalues[resolvable]
    )
    potential = np.fft.ifft2(potential_spectrum).real
    flux_x = np.roll(potential, -1, axis=1) - potential
    flux_y = np.roll(potential, -1, axis=0) - potential
    reconstructed = -(
        flux_x - np.roll(flux_x, 1, axis=1) + flux_y - np.roll(flux_y, 1, axis=0)
    )
    residual = float(np.max(np.abs(reconstructed - values)))
    return values, flux_x, flux_y, residual


def apply_phase_bounds_flux_correction(
    state: LBMState,
    params: LBMParameters,
) -> tuple[LBMState, PhaseBoundsProjectionDiagnostics]:
    """Bound the streamed phase field through conservative periodic face fluxes.

    First, the existing mass-constrained Euclidean box target is computed.
    The zero-mean difference from the streamed field is then represented as
    the divergence of periodic nearest-neighbor face fluxes. Phase populations
    receive the zeroth-moment change with D2Q9 weights, preserving each cell's
    phase first moment. The density change is associated with a matching
    diffusive mass flux; its face momentum transfer is applied conservatively
    to the flow populations. The target solve remains global and classical,
    so this is an opt-in numerical stabilization, not a local collision law or
    a physical constitutive phase flux.
    """
    _validate_state(state)
    phi_raw = np.sum(state.phase, axis=-1)
    raw_mass = float(np.sum(phi_raw))
    projected_phi, target_diagnostics = project_phase_field_mass_conservatively(
        phi_raw, raw_mass
    )
    if not target_diagnostics.applied:
        return state, target_diagnostics

    # A periodic face divergence has exactly zero mean. The helper removes only
    # bisection roundoff in the target projection before solving for its flux.
    phase_increment, flux_x, flux_y, flux_residual = _periodic_flux_for_phase_increment(
        projected_phi - phi_raw
    )
    corrected_phi = phi_raw + phase_increment
    if np.min(corrected_phi) < -1.0 or np.max(corrected_phi) > 1.0:
        raise ArithmeticError(
            "zero-mean flux correction failed to keep phase inside [-1, 1]"
        )
    if flux_residual > 2e-10 * max(1.0, float(np.max(np.abs(phase_increment)))):
        raise ArithmeticError(
            f"periodic phase-flux reconstruction residual is too large: {flux_residual:.3e}"
        )

    phase = state.phase.copy()
    phase += W[None, None, :] * phase_increment[..., None]
    phase[..., 0] += corrected_phi - np.sum(phase, axis=-1)
    corrected_phi = np.sum(phase, axis=-1)
    if np.min(corrected_phi) < -1.0 or np.max(corrected_phi) > 1.0:
        raise ArithmeticError("phase-population re-anchoring failed to enforce bounds")

    bounded_state = LBMState(flow=state.flow.copy(), phase=phase, step=state.step)
    _phi_bounded, _pressure_bounded, velocity_bounded, _mu, _force = macros(
        bounded_state, params
    )
    density_after = params.density(corrected_phi)
    density_slope = 0.5 * (params.rho_liquid - params.rho_gas)
    # The raw streamed phase can imply nonpositive mixture density. Establish
    # the physical momentum baseline only after the bounded phase has been
    # reconstructed. The correction flux then transfers momentum by a
    # periodic divergence, whose global sum is zero.
    momentum_target = density_after[..., None] * velocity_bounded
    for component in range(2):
        x_face_velocity = 0.5 * (
            velocity_bounded[..., component]
            + np.roll(velocity_bounded[..., component], -1, axis=1)
        )
        y_face_velocity = 0.5 * (
            velocity_bounded[..., component]
            + np.roll(velocity_bounded[..., component], -1, axis=0)
        )
        x_momentum_flux = density_slope * flux_x * x_face_velocity
        y_momentum_flux = density_slope * flux_y * y_face_velocity
        momentum_target[..., component] -= (
            x_momentum_flux
            - np.roll(x_momentum_flux, 1, axis=1)
            + y_momentum_flux
            - np.roll(y_momentum_flux, 1, axis=0)
        )
    target_velocity = momentum_target / density_after[..., None]

    flow = state.flow.copy()
    for _ in range(params.force_max_iterations):
        candidate = LBMState(flow=flow, phase=phase, step=state.step)
        _phi, _pressure, current_velocity, _mu, _force = macros(candidate, params)
        velocity_delta = target_velocity - current_velocity
        scale = max(1.0, float(np.max(np.abs(target_velocity))))
        if float(np.max(np.abs(velocity_delta))) <= params.force_tolerance * scale:
            break
        flow += np.einsum("...d,id->...i", velocity_delta, C) * W / CS2
    else:
        raise ArithmeticError("flux-corrected flow momentum did not converge")

    result = LBMState(flow=flow, phase=phase, step=state.step)
    actual_increment = np.sum(result.phase, axis=-1) - phi_raw
    diagnostics = PhaseBoundsProjectionDiagnostics(
        applied=True,
        max_abs_change=float(np.max(np.abs(actual_increment))),
        l1_change=float(np.sum(np.abs(actual_increment))),
        l2_change=float(np.linalg.norm(actual_increment)),
        mass_residual=float(np.sum(np.sum(result.phase, axis=-1)) - raw_mass),
        iterations=target_diagnostics.iterations,
        free_energy_change=phase_free_energy(corrected_phi, params)
        - phase_free_energy(phi_raw, params),
        flux_reconstruction_applied=True,
        max_abs_face_flux=float(max(np.max(np.abs(flux_x)), np.max(np.abs(flux_y)))),
        flux_reconstruction_residual=flux_residual,
        momentum_flux_correction_applied=bool(
            density_slope != 0.0 and (np.any(flux_x != 0.0) or np.any(flux_y != 0.0))
        ),
    )
    return result, diagnostics


def initialize(
    phi: np.ndarray,
    velocity: np.ndarray,
    pressure: np.ndarray | float = 0.0,
    params: LBMParameters = LBMParameters(),
) -> LBMState:
    """Initialize both equilibria for prescribed phase, pressure, and velocity."""
    phi = np.asarray(phi, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    pressure_array = np.broadcast_to(
        np.asarray(pressure, dtype=np.float64), phi.shape
    ).copy()
    if phi.ndim != 2 or min(phi.shape) < 4:
        raise ValueError("phi must be a 2D periodic grid of at least 4x4")
    if (
        velocity.shape != phi.shape + (2,)
        or not np.isfinite(phi).all()
        or not np.isfinite(velocity).all()
    ):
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
    acceleration = -grad_pressure + viscous_force + force / density[..., None]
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
    projection: PhaseBoundsProjectionDiagnostics | None = None,
    profile_correction: ProfileFluxCorrectionDiagnostics | None = None,
) -> LBMDiagnostics:
    phi_new, _, velocity_new, _, _ = macros(result, params)
    if np.min(phi_new) < -1.0 or np.max(phi_new) > 1.0:
        raise ValueError(
            "phase LBM left [-1, 1]; reduce mobility/timestep or revise parameters"
        )
    max_mach_new = float(
        np.max(np.sqrt(np.sum(velocity_new * velocity_new, axis=-1)))
    ) / np.sqrt(CS2)
    if max_mach_new > params.max_mach:
        raise ValueError(
            f"low-Mach limit exceeded after streaming: Ma={max_mach_new:.6g}"
        )
    divergence = (
        gradient(velocity_new[..., 0])[..., 0] + gradient(velocity_new[..., 1])[..., 1]
    )
    phase_before = float(np.sum(source_phi))
    phase_after = float(np.sum(phi_new))
    if abs(phase_after - phase_before) > 1e-10 * max(1.0, abs(phase_before)):
        raise ArithmeticError(
            "periodic D2Q9 phase streaming failed global conservation"
        )
    mixture_mass_before = float(np.sum(source_density))
    mixture_mass_after = float(np.sum(params.density(phi_new)))
    if abs(mixture_mass_after - mixture_mass_before) > 1e-10 * max(
        1.0, abs(mixture_mass_before)
    ):
        raise ArithmeticError("periodic D2Q9 phase update changed total mixture mass")
    momentum_before = np.sum(source_density[..., None] * source_velocity, axis=(0, 1))
    momentum_after = np.sum(
        params.density(phi_new)[..., None] * velocity_new, axis=(0, 1)
    )
    body_force_impulse = mixture_mass_before * np.asarray(
        params.gravity, dtype=np.float64
    )
    momentum_residual = momentum_after - momentum_before - body_force_impulse
    projection = projection or PhaseBoundsProjectionDiagnostics()
    profile_correction = profile_correction or ProfileFluxCorrectionDiagnostics()
    return LBMDiagnostics(
        order_parameter_before=phase_before,
        order_parameter_after=phase_after,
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
        max_speed=float(np.max(np.sqrt(np.sum(velocity_new * velocity_new, axis=-1)))),
        max_mach=max_mach_new,
        max_divergence=float(np.max(np.abs(divergence))),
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


def step(
    state: LBMState,
    params: LBMParameters = LBMParameters(),
) -> tuple[LBMState, LBMDiagnostics]:
    """Apply local BGK collision and periodic streaming.

    ``phase_bounds_policy='mass_conservative_l2'`` adds a global
    mass-constrained box projection after streaming. The
    ``'mass_conservative_flux'`` policy realizes its bounded target through
    periodic conservative face fluxes and corresponding momentum transfer.
    The default ``'reject'`` policy preserves the unmodified kinetic update and
    rejects phase overshoot.
    ``profile_correction_width`` enables the separate local profile/flux
    correction substep; it cannot be combined with the global projection.
    """
    collided, phi, density, velocity = _collide_state(state, params)
    result = stream(collided)
    projection = PhaseBoundsProjectionDiagnostics()
    profile_correction = ProfileFluxCorrectionDiagnostics()
    if params.profile_correction_width is not None:
        result, profile_correction = apply_profile_flux_correction(result, params)
    if params.phase_bounds_policy == "mass_conservative_l2":
        raw_phi = np.sum(result.phase, axis=-1)
        result, projection = project_state_phase_mass_conservatively(
            result, float(np.sum(phi))
        )
        if projection.applied:
            projection = replace(
                projection,
                free_energy_change=phase_free_energy(
                    np.sum(result.phase, axis=-1), params
                )
                - phase_free_energy(raw_phi, params),
            )
    elif params.phase_bounds_policy == "mass_conservative_flux":
        result, projection = apply_phase_bounds_flux_correction(result, params)
    diagnostics = _step_diagnostics(
        phi, density, velocity, result, params, projection, profile_correction
    )
    return result, diagnostics
