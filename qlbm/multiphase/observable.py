"""Reversibly sum the phase fraction in a fixed region of the final lattice."""

from functools import lru_cache
from math import prod

import numpy as np
from numba import njit
from .kernels.moments import Circuit
from .network import local_depth
from .qcfd import WordKernel


@lru_cache(maxsize=32)
def accumulator(pop_width, width):
    """Signed word addition modulo 2**width, with clean sign extension and carry."""
    c = Circuit([pop_width], [width])
    source = c.ins[0][:width]
    padding = c.alloc(width - len(source))
    carry = c.alloc(1)[0]
    for pad in padding:
        c.cx(source[-1], pad)
    c.add(source + padding, c.outs[0], carry)
    for pad in padding:
        c.cx(source[-1], pad)
    c.finish()
    return c


@njit(cache=True)
def _apply_packed(planes, external, sites, width, seq, backward):
    # Gather and scatter individual wire bits across simulator storage layouts.
    # No signed field, phase fraction or control-dependent instruction is constructed.
    wires = np.zeros(width + len(external), np.uint8)
    for index in range(len(sites) * 7):
        pos = len(sites) * 7 - index - 1 if backward else index
        cell = sites[pos // 7]
        plane = (19 + pos % 7) * width
        group, bit = cell // 64, np.uint64(cell % 64)
        for j in range(width):
            wires[j] = (planes[plane + j, group] >> bit) & np.uint64(1)
        wires[width:] = external
        for i in range(len(seq)):
            dest, a, b = seq[len(seq) - 1 - i if backward else i]
            if (a < 0 or wires[a]) and (b < 0 or wires[b]):
                wires[dest] ^= 1
        external[:] = wires[width:]
        for j in range(width):
            former = (planes[plane + j, group] >> bit) & np.uint64(1)
            planes[plane + j, group] ^= (former ^ np.uint64(wires[j])) << bit


class PhaseRegionMass:
    """Unsigned result ticks for the sum of all seven signed h words on selected sites."""

    def __init__(self, shape, k, sites):
        self.cells = prod(shape)
        raw = np.asarray(sites)
        if raw.ndim != 1 or not raw.size or raw.dtype.kind not in "iu":
            raise ValueError("expected a nonempty one-dimensional integer site list")
        if (
            np.any(raw < 0)
            or np.any(raw >= self.cells)
            or len(np.unique(raw)) != len(raw)
        ):
            raise ValueError("region requires distinct valid site indices")
        if k not in (32, 40, 48):
            raise ValueError("unsupported population precision")
        self.sites = np.array(raw, dtype=np.int64, copy=True)
        self.sites.flags.writeable = False
        self.pw = k + 3
        self.width = k + len(raw).bit_length()
        self.kernel = accumulator(self.pw, self.width)
        self.extra = self.kernel.nqubits - self.pw

    def apply(self, planes, external, inverse=False):
        if planes.dtype != np.uint64 or planes.shape != (
            26 * self.pw,
            (self.cells + 63) // 64,
        ):
            raise ValueError("incorrect endpoint bank")
        if external.shape != (self.extra,) or external.dtype != np.uint8:
            raise ValueError("incorrect observable and workspace layout")
        _apply_packed(planes, external, self.sites, self.pw, self.kernel.gates, inverse)

    def append_qiskit(self, circuit, bank_start, extra_start, inverse=False):
        if (
            bank_start < 0
            or extra_start < bank_start + 26 * self.cells * self.pw
            or extra_start + self.extra > circuit.num_qubits
        ):
            raise ValueError("overlapping or unavailable quantum wires")
        gate = WordKernel(self.kernel, inverse, "phase_region_add")
        ext = list(range(extra_start, extra_start + self.extra))
        sites = self.sites[::-1] if inverse else self.sites
        for cell in sites:
            for h in reversed(range(7)) if inverse else range(7):
                start = bank_start + (19 + h) * self.pw * self.cells + int(cell)
                circuit.append(
                    gate,
                    [start + j * self.cells for j in range(self.pw)] + ext,
                    copy=False,
                )

    def resources(self):
        repetitions = int(7 * len(self.sites))
        g = self.kernel.gates
        return dict(
            measured_bits=self.width,
            additional_wires=self.extra,
            clean_ancillas=self.extra - self.width,
            word_additions=repetitions,
            CNOT=int(np.count_nonzero((g[:, 1] >= 0) & (g[:, 2] < 0))) * repetitions,
            Toffoli=int(np.count_nonzero(g[:, 2] >= 0)) * repetitions,
            depth_bound=int(local_depth(g, self.kernel.nqubits)) * repetitions,
        )
