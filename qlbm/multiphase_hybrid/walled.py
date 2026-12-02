"""Classical D2Q9 extension with specular halfway reflection at tank walls.

Even reflection of scalars and reflection of the population direction produce
no penetration and no normal phase flux. This is free-slip, not a modeled
contact angle or no-slip boundary. Four mirrored copies let the existing
periodic collision stencils operate without coupling opposite tank walls.
"""
from __future__ import annotations

import numpy as np

from . import model

_DIRECTIONS = {tuple(c): i for i, c in enumerate(model.C)}
_REFLECT_X = [_DIRECTIONS[(-x, y)] for x, y in model.C]
_REFLECT_Y = [_DIRECTIONS[(x, -y)] for x, y in model.C]


def mirror_scalar(value: np.ndarray) -> np.ndarray:
    across_x = np.concatenate((value, value[:, ::-1]), axis=1)
    return np.concatenate((across_x, across_x[::-1]), axis=0)


def mirror_populations(pop: np.ndarray) -> np.ndarray:
    across_x = np.concatenate((pop, pop[:, ::-1, :][..., _REFLECT_X]), axis=1)
    return np.concatenate((across_x, across_x[::-1, :, :][..., _REFLECT_Y]), axis=0)


class WalledTank:
    """Rectangular closed tank using the original classical collision kernel."""

    def __init__(self, shape: tuple[int, int], params: model.LBMParameters):
        self.ny, self.nx = shape
        if min(shape) < 4:
            raise ValueError("tank must have at least four cells along each axis")
        self.params = params
        self.crop = np.s_[: self.ny, : self.nx]
        gx, gy = params.gravity
        self.acceleration = np.empty((2 * self.ny, 2 * self.nx, 2))
        self.acceleration[..., 0] = gx
        self.acceleration[:, self.nx :, 0] = -gx
        self.acceleration[..., 1] = gy
        self.acceleration[self.ny :, :, 1] = -gy

    def _mirrored_state(self, state: model.LBMState) -> model.LBMState:
        if state.phase.shape[:2] != (self.ny, self.nx):
            raise ValueError("state does not match tank dimensions")
        return model.LBMState(
            mirror_populations(state.flow), mirror_populations(state.phase), state.step
        )

    def _interior(self, state: model.LBMState) -> model.LBMState:
        return model.LBMState(
            state.flow[self.crop].copy(), state.phase[self.crop].copy(), state.step
        )

    def initialize(self, phi: np.ndarray, pressure: np.ndarray) -> model.LBMState:
        if phi.shape != (self.ny, self.nx) or pressure.shape != phi.shape:
            raise ValueError("initial fields do not match tank dimensions")
        state = model.initialize(
            mirror_scalar(phi), np.zeros(self.acceleration.shape),
            pressure=mirror_scalar(pressure), params=self.params,
            body_acceleration=self.acceleration,
        )
        return self._interior(state)

    def fields(self, state: model.LBMState) -> tuple[np.ndarray, np.ndarray]:
        phi, _p, velocity, _mu, _force = model.macros(
            self._mirrored_state(state), self.params,
            body_acceleration=self.acceleration,
        )
        return phi[self.crop].copy(), velocity[self.crop].copy()

    def step(self, state: model.LBMState) -> model.LBMState:
        """Collide locally, stream through reflected ghost image, crop the tank."""
        post = model.collide(
            self._mirrored_state(state), self.params,
            body_acceleration=self.acceleration,
        )
        result = self._interior(model.stream(post))
        before = float(np.sum(state.phase))
        after = float(np.sum(result.phase))
        if abs(after - before) > 1e-11 * max(1.0, abs(before)):
            raise ArithmeticError("walled step changed total phase")
        phi = np.sum(result.phase, axis=-1)
        if float(np.max(np.abs(phi))) > 1.0:
            raise ValueError("walled step left the supported phase range")
        return result
