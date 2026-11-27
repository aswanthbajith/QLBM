"""Public entry points for preparing and evolving a signed population register."""

import numpy as np
from .step import Physics, build
from .evolution import bank_count, schedule


def quantize(populations, k):
    """Round to nearest, assigning the local phase-sum rounding residue to h0."""
    arr = np.asarray(populations)
    if not isinstance(k, (int, np.integer)) or k not in (32, 40, 48):
        raise ValueError("supported fractional precisions are 32, 40 and 48")
    if (
        arr.ndim != 4
        or arr.shape[0] != 26
        or arr.dtype.kind not in "iuf"
        or not np.isfinite(arr).all()
        or np.any(np.abs(arr.astype(float)) >= 4)
    ):
        raise ValueError("expected finite D3Q19+D3Q7 populations with magnitude <4")
    arr = arr.astype(float, copy=False)
    scale = 1 << int(k)
    ticks = np.rint(arr * scale).astype(np.int64)
    phase = np.rint(arr[19:].sum(axis=0) * scale).astype(np.int64)
    if np.any(phase < 0) or np.any(phase > scale):
        raise ValueError("quantized initial phase outside [0,1]")
    ticks[19] += phase - ticks[19:].sum(axis=0)
    return ticks


def evolve(
    populations,
    steps,
    config=Physics(),
    k=48,
    background_offset=None,
    *,
    storage="history",
):
    """Load once, connect all steps, decode the final bank once. No intermediate measurement."""
    ticks = quantize(populations, k)
    program = build(ticks.shape[1:], config, k, background_offset)
    registers = program.bits(bank_count(steps, storage) - 1)
    program.initialize(registers, ticks)
    for source, target, inverse in schedule(steps, storage):
        program.apply_pair(registers, source, target, inverse)
    return program.read(registers, steps if storage == "history" else 1) / program.S
