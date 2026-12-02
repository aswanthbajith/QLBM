"""Reversible wall streaming for signed population amplitudes.

The full-grid path applies the logical basis permutation exactly in NumPy.
The tiny teaching circuit synthesizes that same rule into mixed-polarity
multi-controlled X gates. Neither path submits a physical QPU job.
"""
from functools import lru_cache

import numpy as np

from . import model
from .walled import WalledTank

_DIRECTION = {tuple(c): i for i, c in enumerate(model.C)}


@lru_cache(maxsize=8)
def wall_operator(ny: int, nx: int):
    """Return read-only basis destinations and valid (y,x,direction) labels."""
    if min(ny, nx) < 2:
        raise ValueError("use at least two cells on both axes")
    px = 1 << (nx - 1).bit_length()
    py = 1 << (ny - 1).bit_length()
    y, x, direction = np.indices((ny, nx, 9))
    valid = (16 * (y * px + x) + direction).reshape(-1)
    dx, dy = model.C[direction].astype(np.int64).transpose(3, 0, 1, 2)
    tx, ty = x + dx, y + dy
    crossed_x, crossed_y = (tx < 0) | (tx >= nx), (ty < 0) | (ty >= ny)
    tx, ty = np.where(crossed_x, x, tx), np.where(crossed_y, y, ty)
    dx, dy = np.where(crossed_x, -dx, dx), np.where(crossed_y, -dy, dy)
    moved_d = np.zeros_like(direction)
    for (cx, cy), i in _DIRECTION.items():
        moved_d[(dx == cx) & (dy == cy)] = i
    dest = np.arange(16 * px * py)
    dest[valid] = (16 * (ty * px + tx) + moved_d).reshape(-1)
    if np.unique(dest).size != dest.size:
        raise ArithmeticError("wall basis map is not a permutation")
    dest.flags.writeable = valid.flags.writeable = False
    return dest, valid


def logical_stream(post: model.LBMState) -> model.LBMState:
    """Encode signs separately, stream amplitudes, decode exactly."""
    if post.flow.shape != post.phase.shape or post.phase.ndim != 3 or post.phase.shape[-1] != 9:
        raise ValueError("flow and phase must be matching D2Q9 arrays")
    dest, valid = wall_operator(*post.phase.shape[:2])
    values = np.stack((post.flow.ravel(), post.phase.ravel()), axis=-1)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite population")
    weight = float(np.abs(values).sum())
    if weight == 0:
        return model.LBMState(post.flow.copy(), post.phase.copy(), post.step + 1)
    # Index = ((position, direction) index * 2 + distribution) * 2 + sign.
    labels = 4 * valid[:, None] + np.array([0, 2]) + (values < 0)
    amplitude = np.zeros((dest.size, 4))
    amplitude.reshape(-1)[labels] = np.sqrt(np.abs(values) / weight)
    moved = np.empty_like(amplitude)
    moved[dest] = amplitude
    probs = np.square(moved[valid])
    decoded = weight * (probs[:, ::2] - probs[:, 1::2])
    return model.LBMState(
        decoded[:, 0].reshape(post.flow.shape),
        decoded[:, 1].reshape(post.phase.shape),
        post.step + 1,
    )


def logical_wall_step(tank: WalledTank, state: model.LBMState) -> model.LBMState:
    """Same classical collision as WalledTank, different streaming execution."""
    post = model.collide(
        tank._mirrored_state(state), tank.params, body_acceleration=tank.acceleration
    )
    out = logical_stream(tank._interior(post))
    phi = out.phase.sum(axis=-1)
    before = float(state.phase.sum())
    if np.max(np.abs(phi)) > 1 or abs(float(phi.sum()) - before) > 1e-11 * max(1.0, abs(before)):
        raise ArithmeticError("wall logical step failed phase bounds or conservation")
    return out


def tiny_wall_gates(size: int = 4) -> tuple[int, list[tuple[int, int]]]:
    """Compile basis cycles into mixed-polarity controlled X gates.

    Each pair describes (target bit, control pattern). All other bits are
    controls, so one such gate swaps two labels differing in that target bit.
    The two encoded tags (field and sign) are spectators and omitted here.
    """
    if size != 4:
        raise ValueError("explicit gate synthesis is provided only for the 4×4 demo")
    dest, _ = wall_operator(size, size)
    bits = (dest.size - 1).bit_length()
    seen = set()
    gates = []
    for first in range(dest.size):
        if first in seen:
            continue
        cycle, i = [], first
        while i not in seen:
            seen.add(i)
            cycle.append(i)
            i = int(dest[i])
        for partner in cycle[1:]:
            path = [first]
            for bit in range(bits):
                if (first ^ partner) & (1 << bit):
                    path.append(path[-1] ^ (1 << bit))
            adjacent = [
                ((a ^ b).bit_length() - 1, a & b) for a, b in zip(path, path[1:])
            ]
            gates.extend(adjacent + adjacent[-2::-1])
    return bits, gates


def simulate_gate_list(bits: int, gates: list[tuple[int, int]]) -> np.ndarray:
    """Apply each actual logical gate to every label of the small register."""
    labels = np.arange(1 << bits)
    for target, pattern in gates:
        bit = 1 << target
        selected = (labels & ~bit) == pattern
        labels[selected] ^= bit
    return labels


def optional_qiskit_circuit(bits: int, gates: list[tuple[int, int]]):
    """Build the small circuit using X and MCX with open controls conjugated."""
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(bits, name="wall_stream")
    for target, pattern in gates:
        controls = [i for i in range(bits) if i != target]
        zero = [i for i in controls if not pattern & (1 << i)]
        for i in zero:
            circuit.x(i)
        circuit.mcx(controls, target)
        for i in zero:
            circuit.x(i)
    return circuit
