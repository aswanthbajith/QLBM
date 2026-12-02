"""Reversible D3Q19 phase stencil, normal and all six moving D3Q7 sources.

The 19 input words are in classical stencil order. All intermediate values stay
on circuit wires. Only a constant unit conversion depends on interface width.
"""

from functools import lru_cache
from math import isqrt

import numpy as np

from qlbm.multiphase.kernels.phase_product import Product
from qlbm.multiphase.kernels.basis import pack_words, read_words
from qlbm.multiphase.lattice import neighbors
from qlbm.multiphase.kernels.moments import Circuit
from qlbm.multiphase.kernels.stencil import Stencil
from qlbm.multiphase.kernels.norm_squared import GradientNormSquared
from qlbm.multiphase.kernels.basis import _execute


def remap(gates, wires):
    gates = np.asarray(gates, dtype=np.int32)
    wires = np.asarray(wires, dtype=np.int32)
    return np.where(gates < 0, -1, wires[np.maximum(gates, 0)])


def copy_word(circuit, source, target):
    if len(source) != len(target):
        raise ValueError("word widths differ")
    for a, b in zip(source, target):
        circuit.cx(a, b)


class ConnectedInterface(Circuit):
    """Outputs three normals, three opposite source pairs, and the active flag."""

    def __init__(self, k=48):
        self.stencil = Stencil(k, laplacian=False, compact=True)
        norm = GradientNormSquared(k)
        product = Product(k)
        self.k, self.S, self.cut = k, 1 << k, norm.cut
        # Bound the normal error from truncating the root to less than 1/4 tick.
        lower = isqrt(self.cut + 1)
        guard = max(0, (4 * self.S + 1).bit_length() - lower.bit_length())
        while (lower << guard) <= 4 * self.S + 1:
            guard += 1
        self.guard = guard
        w = k + 2
        super().__init__(self.stencil.input_widths, [w] * 9 + [2])
        grad = [self.alloc(width) for width in self.stencil.output_widths]
        limbs = [self.alloc(width) for width in norm.output_widths]
        squared = limbs[0] + limbs[1]
        flag = limbs[2][0]
        nw = (len(squared) + 1) // 2 + guard
        root = self.alloc(nw)
        root_remainder = self.alloc(2 * nw + 3)
        div_rem = self.alloc(nw + k + 3)
        quotient = self.alloc(w)
        trial, mask = self.alloc(len(div_rem)), self.alloc(len(div_rem))
        carry = self.alloc(1)[0]
        factor, strength, minus_strength = [self.alloc(w) for _ in range(3)]
        pworkspace = product.size - 4 * w
        aux = self.alloc(
            max(
                self.stencil.resources()["workspace"],
                norm.resources()["workspace"],
                pworkspace,
            )
        )

        stencil_gates = remap(
            self.stencil.gates,
            sum(self.ins, [])
            + sum(grad, [])
            + aux[: self.stencil.resources()["workspace"]],
        )
        norm_inputs = sum(
            (word[:width] for word, width in zip(grad, norm.input_widths)), []
        )
        norm_gates = remap(
            norm.gates,
            norm_inputs + sum(limbs, []) + aux[: norm.resources()["workspace"]],
        )

        def take_trial(target, decision):
            """Unsigned compare/subtract. The spare sign bit starts clear."""
            a, m = trial[: len(target)], mask[: len(target)]
            self.add(a, target, carry, subtract=True)
            self.cx(target[-1], decision)
            for x, y in zip(a, m):
                self.ccx(decision, x, y)
            self.add(m, target, carry)
            for x, y in zip(a, m):
                self.ccx(decision, x, y)
            self.x(decision)

        def take_gates():
            block = np.asarray(self.g, np.int32).reshape(-1, 3)
            self.g = []
            return block

        # After testing bit j, the running residual equals (N << 2g) - root**2.
        copy_word(self, squared, root_remainder[2 * guard : 2 * guard + len(squared)])
        for j in reversed(range(nw)):
            target = root_remainder[2 * j : 2 * j + (nw - j + 3)]
            self.x(trial[0])
            high = root[j + 1 :]
            copy_word(self, high, trial[2 : 2 + len(high)])
            take_trial(target, root[j])
            copy_word(self, high, trial[2 : 2 + len(high)])
            self.x(trial[0])
        sqrt_gates = take_gates()
        blocks = [stencil_gates, norm_gates, sqrt_gates]
        for gradient, destination in zip(grad, self.outs[:3]):
            signed = gradient[: norm.input_widths[0]]
            sign = signed[-1]
            start = k + guard
            mag = div_rem[start : start + len(signed)]
            # Load abs(G) into the high part of the unsigned division numerator.
            for x, y in zip(signed[:-1], mag[:-1]):
                self.cx(x, y)
                self.cx(sign, y)
            self.cx(sign, trial[0])
            self.add(trial[: len(mag)], mag, carry)
            self.cx(sign, trial[0])
            # Adding floor(root/2) rounds the unsigned quotient to nearest.
            copy_word(self, root[1:], trial[: nw - 1])
            self.add(trial[: len(div_rem)], div_rem, carry)
            copy_word(self, root[1:], trial[: nw - 1])
            copy_word(self, root, trial[:nw])
            for j in reversed(range(k + 1)):
                take_trial(div_rem[j : j + nw + 2], quotient[j])
            copy_word(self, root, trial[:nw])
            # Restore sign before writing the normal. A zero cutoff flag masks
            # even a dummy zero-denominator division and all scratch is reversed.
            for q in quotient:
                self.cx(sign, q)
            self.cx(sign, trial[0])
            self.add(trial[:w], quotient, carry)
            self.cx(sign, trial[0])
            division = take_gates()
            for q, out in zip(quotient, destination):
                self.ccx(flag, q, out)
            blocks.extend([division, take_gates(), division[::-1]])
        self.cx(flag, self.outs[-1][0])
        blocks.extend(
            [take_gates(), sqrt_gates[::-1], norm_gates[::-1], stencil_gates[::-1]]
        )

        # B = round(A*(S-A)/S), computed once from the centre phase word.
        self.const(self.S, factor)
        self.add(self.ins[0], factor, carry, subtract=True)
        make_factor = take_gates()
        make_strength = remap(
            product.gates,
            self.ins[0] + factor + strength + minus_strength + aux[:pworkspace],
        )
        blocks.extend([make_factor, make_strength])
        for d in range(3):
            positive, negative = self.outs[3 + 2 * d : 5 + 2 * d]
            blocks.append(
                remap(
                    product.gates,
                    self.outs[d] + strength + positive + negative + aux[:pworkspace],
                )
            )
        blocks.extend([make_strength[::-1], make_factor[::-1]])
        self.gates = np.concatenate(blocks)
        del self.g

    def domain(self, values):
        values = np.asarray(values)
        eps = max(1, int(np.ceil(1e-10 * self.S)))
        if (
            values.ndim != 2
            or values.shape[1] != 19
            or not len(values)
            or not np.issubdtype(values.dtype, np.signedinteger)
            or np.any(values < -eps)
            or np.any(values > self.S + eps)
        ):
            raise ValueError(
                "expected 19 fixed-point phase words per cell within physical tolerance"
            )
        return values.astype(np.int64, copy=False)

    def evaluate(self, values, verify=True):
        return super().evaluate(self.domain(values), verify)

    def reference(self, values):
        """Integer specification independent of the square-root and division gates."""
        v = self.domain(values)
        gradients = self.stencil.reference(v)
        rows = []
        for a, g in zip(v[:, 0].tolist(), gradients.tolist()):
            n = sum(t * t for t in g)
            active = n > self.cut
            normals = [0, 0, 0]
            if active:
                root = isqrt(n << (2 * self.guard))
                normals = [
                    (-1 if t < 0 else 1)
                    * (((abs(t) << (self.k + self.guard)) + root // 2) // root)
                    for t in g
                ]
            b = (a * (self.S - a) + self.S // 2) // self.S
            pairs = []
            for t in normals:
                p = (t * b + self.S // 2) // self.S
                pairs.extend((p, -p))
            rows.append(normals + pairs + [int(active)])
        return np.asarray(rows, dtype=np.int64)

    def inputs_from_field(self, alpha):
        a = np.asarray(alpha, dtype=float)
        if (
            a.ndim != 3
            or not a.size
            or not np.isfinite(a).all()
            or np.any(a < -1e-10)
            or np.any(a > 1 + 1e-10)
        ):
            raise ValueError("expected a finite three-dimensional phase field")
        return self.domain(
            np.rint(neighbors(a).reshape(19, -1).T * self.S).astype(np.int64)
        )

    def source(self, alpha, xi, timings=None):
        """Normal solver entry. Measure six source words per cell; the rest direction is identically zero."""
        from time import perf_counter

        if not np.isfinite(xi) or xi <= 0:
            raise ValueError("interface width must be positive and finite")
        start = perf_counter()
        v = self.inputs_from_field(alpha)
        gathered = perf_counter()
        cells = len(v)
        wires = np.zeros((self.nqubits, (cells + 63) // 64), dtype=np.uint64)
        pack_words(wires, 0, v, self.k + 2)
        packed = perf_counter()
        _execute(self.gates, wires)
        executed = perf_counter()
        ticks = read_words(wires, self.outs[3][0], cells, 6, self.k + 2)
        result = np.zeros((7, *np.shape(alpha)))
        result[1:] = ticks.T.reshape(6, *np.shape(alpha)) / (2 * xi * self.S)
        if timings is not None:
            finished = perf_counter()
            timings.update(
                gather_quantize=gathered - start,
                pack_load=packed - gathered,
                gates=executed - packed,
                read_decode=finished - executed,
                end_to_end=finished - start,
            )
        return result


@lru_cache(maxsize=2)
def circuit(k=48):
    return ConnectedInterface(k)
