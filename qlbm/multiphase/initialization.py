"""Small reproducible initial conditions for the D3Q19/D3Q7 solver."""

from math import isfinite

import numpy as np

from .lattice import W7, W19


def dam_break_populations(shape=(2, 2, 2), *, axis="x", fill_fraction=0.5, pressure=1.0):
    """Prepare a stationary hydrostatic-free liquid block in lattice units.

    ``shape`` is ordered ``(z, y, x)``. The pressure populations are initialized
    at zero velocity, and the D3Q7 populations sum to a sharp 0/1 phase field.
    This is a minimal executable initial condition, not a validated benchmark
    setup or a hydrostatic pressure initialization.
    """
    shape = tuple(shape)
    if len(shape) != 3 or any(
        isinstance(n, (bool, np.bool_))
        or not isinstance(n, (int, np.integer))
        or n < 2
        or n & (n - 1)
        for n in shape
    ):
        raise ValueError("shape must contain three powers of two, each at least 2")
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be x, y or z")
    if isinstance(fill_fraction, (bool, np.bool_)) or not isfinite(fill_fraction):
        raise ValueError("fill_fraction must be finite and strictly between 0 and 1")
    if not 0.0 < fill_fraction < 1.0:
        raise ValueError("fill_fraction must be strictly between 0 and 1")
    if isinstance(pressure, (bool, np.bool_)) or not isfinite(pressure) or pressure <= 0:
        raise ValueError("pressure must be a positive finite lattice-unit value")

    axis_index = {"z": 0, "y": 1, "x": 2}[axis]
    extent = shape[axis_index]
    split = min(extent - 1, max(1, int(round(fill_fraction * extent))))
    coordinates = np.indices(shape)[axis_index]
    phase = (coordinates < split).astype(np.float64)

    populations = np.zeros((26, *shape), dtype=np.float64)
    populations[:19] = W19.reshape((19, 1, 1, 1)) * pressure
    populations[19:] = W7.reshape((7, 1, 1, 1)) * phase
    return populations
