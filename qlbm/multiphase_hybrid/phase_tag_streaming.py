"""Experimental, exact logical streaming with explicit gas and liquid tags."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import model
from .wall_streaming import wall_operator
from .walled import WalledTank


@lru_cache(maxsize=8)
def _register_layout(ny: int, nx: int) -> tuple[int, np.ndarray]:
    """Padded register size and physical addresses, without a streaming map."""
    px = 1 << (nx - 1).bit_length()
    py = 1 << (ny - 1).bit_length()
    y, x, direction = np.indices((ny, nx, 9))
    valid = (16 * (y * px + x) + direction).reshape(-1)
    valid.flags.writeable = False
    return 16 * px * py, valid


def encode_phase_tags(post: model.LBMState) -> tuple[np.ndarray, float]:
    """Pack amplitudes as [address, family/phase channel, sign].

    Channel 0 is hydrodynamic, 1 is unused, 2 is gas and 3 is liquid.
    Sign 0 is positive; sign 1 is negative. The phase branches are a
    signed change of variables, not two independent kinetic distributions.
    """
    if post.flow.shape != post.phase.shape or post.phase.ndim != 3 or post.phase.shape[-1] != 9:
        raise ValueError("flow and phase must be matching D2Q9 arrays")
    size, valid = _register_layout(*post.phase.shape[:2])
    if not np.all(np.isfinite(post.flow)) or not np.all(np.isfinite(post.phase)):
        raise ValueError("nonfinite population")
    gas = 0.5 * (model.W - post.phase)
    liquid = 0.5 * (model.W + post.phase)
    packed = np.stack((post.flow, gas, liquid), axis=-1).reshape(-1, 3)
    scale = float(np.abs(packed).sum())
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("invalid amplitude normalization")
    amplitudes = np.zeros((size, 4, 2), dtype=np.float64)
    amplitudes[valid[:, None], np.array([0, 2, 3]), (packed < 0).astype(np.intp)] = (
        np.sqrt(np.abs(packed) / scale)
    )
    return amplitudes, scale


def phase_tagged_stream(
    post: model.LBMState,
) -> tuple[model.LBMState, np.ndarray, np.ndarray]:
    """Move each tagged amplitude and decode flow, signed phase, gas and liquid."""
    amplitudes, scale = encode_phase_tags(post)
    dest, _ = wall_operator(*post.phase.shape[:2])
    moved = np.empty_like(amplitudes)
    moved[dest] = amplitudes
    return decode_phase_tags(post, moved, scale)


def decode_phase_tags(
    post: model.LBMState, moved: np.ndarray, scale: float,
) -> tuple[model.LBMState, np.ndarray, np.ndarray]:
    """Decode streamed amplitudes; only index physical labels, never move them."""
    size, valid = _register_layout(*post.phase.shape[:2])
    if moved.shape != (size, 4, 2) or not np.isfinite(moved).all():
        raise ValueError("invalid streamed amplitudes")
    values = moved[valid]
    probabilities = np.square(np.abs(values)) if np.iscomplexobj(values) else np.square(values)
    signed = scale * (probabilities[..., 0] - probabilities[..., 1])
    flow = signed[:, 0].reshape(post.flow.shape)
    gas = signed[:, 2].reshape(post.phase.shape)
    liquid = signed[:, 3].reshape(post.phase.shape)
    return model.LBMState(flow, liquid - gas, post.step + 1), gas, liquid


def phase_tagged_step(tank: WalledTank, state: model.LBMState) -> model.LBMState:
    """Keep classical collision and gravity; replace only wall streaming."""
    post = model.collide(
        tank._mirrored_state(state), tank.params, body_acceleration=tank.acceleration
    )
    out, gas, liquid = phase_tagged_stream(tank._interior(post))
    validate_phase_tagged_step(state, out, gas, liquid)
    return out


def validate_phase_tagged_step(
    state: model.LBMState, out: model.LBMState, gas: np.ndarray, liquid: np.ndarray,
) -> None:
    phi = out.phase.sum(axis=-1)
    before = float(state.phase.sum())
    if np.max(np.abs(phi)) > 1 or abs(float(phi.sum()) - before) > 1e-11 * max(1.0, abs(before)):
        raise ArithmeticError("phase-tagged wall step failed phase bounds or conservation")
    if not np.allclose((gas + liquid).sum(axis=-1), 1.0, rtol=0.0, atol=1e-12):
        raise ArithmeticError("phase-tagged wall step failed gas/liquid complementarity")
