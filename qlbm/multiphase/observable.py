"""Reversible readout of regional phase mass and transport through an internal plane."""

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
def _apply_packed(planes, external, terms, width, seq, backward):
    # Gather and scatter individual wire bits across simulator storage layouts.
    # No signed field, phase fraction or control-dependent instruction is constructed.
    wires = np.zeros(width + len(external), np.uint8)
    for index in range(len(terms)):
        pos = len(terms) - index - 1 if backward else index
        cell, direction, subtract = terms[pos]
        undo = backward != bool(subtract)
        plane = (19 + direction) * width
        group, bit = cell // 64, np.uint64(cell % 64)
        for j in range(width):
            wires[j] = (planes[plane + j, group] >> bit) & np.uint64(1)
        wires[width:] = external
        for i in range(len(seq)):
            dest, a, b = seq[len(seq) - 1 - i if undo else i]
            if (a < 0 or wires[a]) and (b < 0 or wires[b]):
                wires[dest] ^= 1
        external[:] = wires[width:]
        for j in range(width):
            former = (planes[plane + j, group] >> bit) & np.uint64(1)
            planes[plane + j, group] ^= (former ^ np.uint64(wires[j])) << bit


class _PhaseSum:
    def _layout(self, shape, k, width, terms):
        if k not in (32, 40, 48):
            raise ValueError("unsupported population precision")
        self.cells = prod(shape)
        self.shape = tuple(shape)
        self.pw = k + 3
        self.width = width
        self.terms = np.asarray(terms, dtype=np.int64)
        self.terms.flags.writeable = False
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
        _apply_packed(planes, external, self.terms, self.pw, self.kernel.gates, inverse)

    def append_qiskit(self, circuit, bank_start, extra_start, inverse=False):
        if (
            bank_start < 0
            or extra_start < bank_start + 26 * self.cells * self.pw
            or extra_start + self.extra > circuit.num_qubits
        ):
            raise ValueError("overlapping or unavailable quantum wires")
        add = WordKernel(self.kernel, False, self.gate_name)
        sub = add.inverse()
        ext = list(range(extra_start, extra_start + self.extra))
        for cell, h, subtract in self.terms[::-1] if inverse else self.terms:
            start = bank_start + (19 + int(h)) * self.pw * self.cells + int(cell)
            circuit.append(
                sub if bool(subtract) != inverse else add,
                [start + j * self.cells for j in range(self.pw)] + ext,
                copy=False,
            )

    def decode(self, output):
        value = sum(int(bit) << i for i, bit in enumerate(output[: self.width]))
        if self.signed and value & (1 << (self.width - 1)):
            return value - (1 << self.width)
        return value

    def resources(self):
        repetitions = len(self.terms)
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


class PhaseRegionMass(_PhaseSum):
    """Unsigned ticks for the sum of all seven signed h words on selected sites."""

    signed = False
    gate_name = "phase_region_add"

    def __init__(self, shape, k, sites):
        raw = np.asarray(sites)
        if raw.ndim != 1 or not raw.size or raw.dtype.kind not in "iu":
            raise ValueError("expected a nonempty one-dimensional integer site list")
        if (
            np.any(raw < 0)
            or np.any(raw >= prod(shape))
            or len(np.unique(raw)) != len(raw)
        ):
            raise ValueError("region requires distinct valid site indices")
        self.sites = np.array(raw, dtype=np.int64, copy=True)
        self.sites.flags.writeable = False
        terms = [(cell, h, 0) for cell in self.sites for h in range(7)]
        self._layout(shape, k, k + len(raw).bit_length(), terms)


class PhasePlaneFlux(_PhaseSum):
    """Signed phase transported from index cut to cut+1 in the last streamed step.

    axis is 'x', 'y' or 'z'. The cut spans the two transverse dimensions of
    the closed rectangular lattice. Both opposing D3Q7 populations are read
    at their destinations, after the production flux limiter and streaming.
    """

    signed = True
    gate_name = "phase_flux_add"

    def __init__(self, shape, k, axis, cut):
        if axis not in ("x", "y", "z") or len(shape) != 3 or min(shape) < 1:
            raise ValueError("expected a three-dimensional lattice and x, y or z axis")
        d = ("z", "y", "x").index(axis)
        if (
            isinstance(cut, bool)
            or not isinstance(cut, (int, np.integer))
            or not 0 <= cut < shape[d] - 1
        ):
            raise ValueError("cut must be an integer naming an internal plane")
        if k not in (32, 40, 48):
            raise ValueError("unsupported population precision")
        indices = np.arange(prod(shape)).reshape(shape)
        lo, hi = [np.take(indices, i, axis=d).ravel() for i in (cut, cut + 1)]
        positive = 1 + 2 * (2 - d)
        terms = [(cell, positive, 0) for cell in hi] + [
            (cell, positive + 1, 1) for cell in lo
        ]
        # Bound the difference using the complete signed word domain.
        width = 1 + (len(lo) * ((1 << (int(k) + 3)) - 1)).bit_length()
        self.axis, self.cut = axis, int(cut)
        self._layout(shape, k, width, terms)
