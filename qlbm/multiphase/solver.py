"""Public entry points for preparing and evolving a signed population register."""

import numpy as np

from .evolution import bank_count, schedule
from .step import Physics, build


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
    banks=None,
    share_faces=False,
    region_sites=None,
    recycle_workspace=False,
    flux_plane=None,
    phase_momentum="baseline",
    compact_arithmetic=False,
    pressure_transport="original",
    capillary_force="cell",
):
    """Load once and decode the final bank, regional phase mass or last-step flux.

    region_sites contains flattened C-order site indices in (z,y,x) geometry.
    flux_plane=(axis, cut) selects net transfer in the positive axis direction
    from cut to cut+1. Either observable retains just the input and the signed
    or unsigned sum after reversing evolution. capillary_force is forwarded to
    the timestep compiler (cell or paired_face). One tick is 2**-k cell units.
    """
    ticks = quantize(populations, k)
    if region_sites is not None and flux_plane is not None:
        raise ValueError("select a single endpoint observable per execution")
    from .observable import PhasePlaneFlux, PhaseRegionMass

    observable = None
    if region_sites is not None:
        observable = PhaseRegionMass(ticks.shape[1:], k, region_sites)
    elif flux_plane is not None:
        if not isinstance(flux_plane, (tuple, list)) or len(flux_plane) != 2:
            raise ValueError("flux_plane requires (axis, cut)")
        observable = PhasePlaneFlux(ticks.shape[1:], k, *flux_plane)
    program = build(
        ticks.shape[1:],
        config,
        k,
        background_offset,
        share_faces=share_faces,
        recycle_workspace=recycle_workspace,
        phase_momentum=phase_momentum,
        compact_arithmetic=compact_arithmetic,
        pressure_transport=pressure_transport,
        capillary_force=capillary_force,
    )
    opts = dict(banks=banks, for_observable=observable is not None)
    registers = program.bits(bank_count(steps, storage, **opts) - 1)
    program.initialize(registers, ticks)
    for source, target, inverse in schedule(steps, storage, **opts):
        program.apply_pair(registers, source, target, inverse)
    end = steps if storage == "history" else 1
    if observable is None:
        return program.read(registers, end) / program.S
    output = np.zeros(observable.extra, np.uint8)
    observable.apply(registers[end * program.bank : (end + 1) * program.bank], output)
    for source, target, inverse in schedule(steps, storage, True, **opts):
        program.apply_pair(registers, source, target, inverse)
    return observable.decode(output)
