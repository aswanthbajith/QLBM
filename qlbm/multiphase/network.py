"""A gate circuit with one physical wire per (bit plane, lattice site).

Independent sites are packed in uint64 lanes for basis-state simulation. Routing
is a list of cross-site CNOTs with a geometry-only map. The simulator never
uses decoded populations to select gates. Every stored intermediate is reversed.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import prod

import numpy as np
from numba import njit
from . import gates
from .transport import apply_layer, layers


@njit(cache=True)
def local(z, seq, ids, reverse, last_mask):
    groups = z.shape[1]
    for i in range(len(seq)):
        t, a, b = seq[len(seq) - 1 - i if reverse else i]
        dest = ids[t]
        if a < 0:
            for g in range(groups - 1):
                z[dest, g] ^= np.uint64(0xFFFFFFFFFFFFFFFF)
            z[dest, groups - 1] ^= last_mask
        elif b < 0:
            source = ids[a]
            for g in range(groups):
                z[dest, g] ^= z[source, g]
        else:
            left, right = ids[a], ids[b]
            for g in range(groups):
                z[dest, g] ^= z[left, g] & z[right, g]


@njit(cache=True)
def cx_route(z, src, dst, order):
    for c in range(len(order)):
        other = order[c]
        if other >= 0:
            for j in range(len(src)):
                bit = (z[src[j], other // 64] >> np.uint64(other % 64)) & np.uint64(1)
                z[dst[j], c // 64] ^= bit << np.uint64(c % 64)


@njit(cache=True)
def local_depth(seq, size):
    depth = np.zeros(size, np.int64)
    for t, a, b in seq:
        level = depth[t]
        if a >= 0:
            level = max(level, depth[a])
        if b >= 0:
            level = max(level, depth[b])
        depth[t] = level + 1
        if a >= 0:
            depth[a] = level + 1
        if b >= 0:
            depth[b] = level + 1
    return depth.max()


@lru_cache(maxsize=300)
def profile(block):
    g = block.gates
    return (
        int((g[:, 1] < 0).sum()),
        int(((g[:, 1] >= 0) & (g[:, 2] < 0)).sum()),
        int((g[:, 2] >= 0).sum()),
        int(local_depth(g, block.nqubits)),
    )


@dataclass
class Local:
    block: object
    wires: np.ndarray

    def apply(self, z, layout, reverse, mask):
        local(z, self.block.gates, layout[self.wires], reverse, mask)


@dataclass
class Route:
    src: np.ndarray
    dst: np.ndarray
    order: object = None

    def apply(self, z, layout, reverse, mask):
        src, dst = layout[self.src], layout[self.dst]
        if self.order is None:
            z[dst] ^= z[src]
        else:
            cx_route(z, src, dst, self.order)


@dataclass
class SetBits:
    dst: np.ndarray
    mask: np.ndarray

    def apply(self, z, layout, reverse, mask):
        z[layout[self.dst]] ^= self.mask


def pack(values, width):
    flat = np.asarray(values, dtype=np.int64).ravel()
    padded = np.zeros(((len(flat) + 63) // 64) * 64, np.int64)
    padded[: len(flat)] = flat
    planes = ((padded[None, :] >> np.arange(width)[:, None]) & 1).astype(np.uint8)
    return np.ascontiguousarray(np.packbits(planes, axis=1, bitorder="little")).view(
        "<u8"
    )


def unpack(planes, n):
    bits = np.unpackbits(
        np.ascontiguousarray(planes).view(np.uint8), axis=1, bitorder="little"
    )[:, :n]
    weights = 1 << np.arange(len(planes), dtype=np.int64)
    weights[-1] *= -1
    return weights @ bits.astype(np.int64)


class Tape:
    def __init__(self, shape, k, *, compact_arithmetic=False):
        shape = tuple(shape)
        if len(shape) != 3 or any(
            not isinstance(x, (int, np.integer)) or x < 2 or x & (x - 1) for x in shape
        ):
            raise ValueError("three power-of-two dimensions >=2 required")
        if not isinstance(k, (int, np.integer)) or k not in (32, 40, 48):
            raise ValueError("supported fractional precisions are 32, 40 and 48")
        self.shape = tuple(int(x) for x in shape)
        self.n = prod(self.shape)
        k = int(k)
        self.compact_arithmetic = compact_arithmetic
        self.k, self.S, self.width = k, 1 << k, k + 9
        self.pw = k + 3
        self.cursor = self.scratch = 0
        self.inputs = [self.allocate(self.pw) for _ in range(26)]
        self.outputs = [self.allocate(self.pw) for _ in range(26)]
        self.bank = 26 * self.pw
        self.ops = []
        self.consts, self.fitted, self.neighbours = {}, {}, {}
        self.positions = np.indices(self.shape).reshape(3, -1).T
        self.last_mask = np.uint64((1 << ((self.n - 1) % 64 + 1)) - 1)
        self.stage = "setup"
        self.stages = []
        self.narrow_checks = {}
        self.post = []

    def allocate(self, width):
        if getattr(self, "closed_for_allocation", False):
            raise ValueError("cannot allocate on a finalized physical layout")
        start = self.cursor
        self.cursor += width
        return tuple(range(start, start + width))

    def append(self, op):
        if getattr(self, "closed_for_allocation", False):
            raise ValueError("cannot append to a finalized physical layout")
        self.ops.append(op)
        self.stages.append(self.stage)

    def fit(self, word, width):
        if len(word) >= width:
            if len(word) > width:
                self.narrow_checks.setdefault(len(self.ops), []).append((word, width))
            return word[:width]
        key = word, width
        if key not in self.fitted:
            high = self.allocate(width - len(word))
            self.append(
                Route(np.full(len(high), word[-1], np.int32), np.array(high, np.int32))
            )
            self.fitted[key] = word + high
        return self.fitted[key]

    def constant(self, ticks, width=None):
        width = width or self.width
        value = np.broadcast_to(ticks, self.shape)
        key = (int(value.flat[0]), width) if np.ndim(ticks) == 0 else None
        if key is not None and key in self.consts:
            return self.consts[key]
        result = self.allocate(width)
        masks = pack(value, width)
        hit = masks.any(axis=1)
        if np.any(hit):
            self.append(SetBits(np.array(result, np.int32)[hit], masks[hit]))
        if key is not None:
            self.consts[key] = result
        return result

    def call(self, block, *words):
        args = [self.fit(x, w) for x, w in zip(words, block.input_widths, strict=True)]
        out = [self.allocate(w) for w in block.output_widths]
        unused = block.nqubits - block.inputs - block.outputs
        self.scratch = max(self.scratch, unused)
        wires = [bit for word in args + out for bit in word]
        wires.extend(range(-1, -unused - 1, -1))
        self.append(Local(block, np.array(wires, np.int32)))
        return out

    def lin(self, *terms):
        coefficients = Counter()
        for a, x in terms:
            coefficients[x] += int(a)
        terms = [(x, a) for x, a in coefficients.items() if a]
        if not terms:
            return self.constant(0)
        if len(terms) == 1 and terms[0][1] == 1:
            return terms[0][0]
        return self.call(
            gates.combination(self.width, tuple(a for x, a in terms)),
            *(x for x, a in terms),
        )[0]

    def add(self, *words):
        return self.lin(*((1, x) for x in words))

    def sub(self, x, y):
        return self.lin((1, x), (-1, y))

    def scale(self, x, factor):
        ticks = round(factor * self.S)
        if ticks % self.S == 0:
            return self.lin((ticks // self.S, x))
        if self.compact_arithmetic and 0 < ticks < self.S and ticks.bit_count() == 1:
            shift = self.k - (ticks.bit_length() - 1)
            return self.call(gates.rounded_shift(self.width, self.k, shift), x)[0]
        return self.call(gates.scale_by(self.width, self.k, ticks), x)[0]

    def mul(self, x, y):
        # Make controls physically distinct in a square.
        if x == y:
            y = self.route(x)
        return self.call(
            gates.product(self.width, self.k, compact=self.compact_arithmetic), x, y
        )[0]

    def div(self, x, positive):
        return self.call(gates.divide(self.width, self.k), x, positive)[0]

    def where(self, flag, yes, no):
        if yes == no:
            return yes
        return self.call(gates.choose(self.width), flag, yes, no)[0]

    def lt(self, x, y):
        return self.sub(x, y)[-1:]

    def minimum(self, x, y):
        return self.where(self.lt(x, y), x, y)

    def maximum(self, x, y):
        return self.where(self.lt(x, y), y, x)

    def route(self, word, order=None):
        out = self.allocate(len(word))
        self.append(Route(np.array(word, np.int32), np.array(out, np.int32), order))
        return out

    def neighbour(self, word, xyz, padding="edge"):
        offset = tuple(int(c) for c in xyz[::-1])
        if not any(offset):
            return word
        key = word, offset, padding
        if key not in self.neighbours:
            p = self.positions + offset
            valid = ((p >= 0) & (p < self.shape)).all(axis=1)
            order = np.ravel_multi_index(
                np.clip(p, 0, np.asarray(self.shape) - 1).T, self.shape
            )
            if padding == "zero":
                order = np.where(valid, order, -1)
            self.neighbours[key] = self.route(word, order.astype(np.int32))
        return self.neighbours[key]

    def any_site(self, flag):
        for j in range((self.n - 1).bit_length()):
            other = self.route(flag, np.arange(self.n, dtype=np.int32) ^ (1 << j))
            flag = self.call(gates.boolean_or(), flag, other)[0]
        return flag

    def bits(self, steps):
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("positive timestep count required")
        return np.zeros(
            (self.cursor + self.scratch + (steps - 1) * self.bank, (self.n + 63) // 64),
            np.uint64,
        )

    def initialize(self, z, populations):
        fields = np.asarray(populations)
        if fields.shape != (26, *self.shape) or fields.dtype.kind != "i":
            raise ValueError("expected 26 signed integer fields (z,y,x)")
        if np.any(fields < -(1 << (self.pw - 1))) or np.any(
            fields >= (1 << (self.pw - 1))
        ):
            raise ValueError("input population word overflow")
        alpha = fields[19:].sum(axis=0)
        if np.any(alpha < 0) or np.any(alpha > self.S):
            raise ValueError("initial phase outside [0,1]")
        for ids, field in zip(self.inputs, fields, strict=True):
            z[list(ids)] = pack(field, self.pw)

    def number_of_banks(self, z):
        if z.ndim != 2 or z.dtype != np.uint64 or z.shape[1] != (self.n + 63) // 64:
            raise ValueError("wrong packed register size or type")
        extra = len(z) - self.cursor - self.scratch
        if extra < 0 or extra % self.bank:
            raise ValueError("register has incomplete banks")
        return 2 + extra // self.bank

    def read(self, z, step):
        if not isinstance(
            step, (int, np.integer)
        ) or not 0 <= step < self.number_of_banks(z):
            raise ValueError("bank outside allocated history")
        start = step * self.bank
        return np.stack(
            [
                unpack(z[start + i * self.pw : start + (i + 1) * self.pw], self.n)
                for i in range(26)
            ]
        ).reshape(26, *self.shape)

    def pair_layout(self, banks, source, target):
        if source == target or min(source, target) < 0 or max(source, target) >= banks:
            raise ValueError("two distinct allocated population banks required")
        layout = np.arange(self.cursor + self.scratch, dtype=np.int32)
        layout[: self.bank] += source * self.bank
        layout[self.bank : 2 * self.bank] += (target - 1) * self.bank
        layout[2 * self.bank :] += (banks - 2) * self.bank
        return layout

    def stream(self, z, target, reverse):
        schedule = layers(self.shape)
        for pairs in reversed(schedule) if reverse else schedule:
            apply_layer(z, target * self.bank, self.n, self.pw, pairs)

    def apply_pair(self, z, source, target, inverse=False):
        layout = self.pair_layout(self.number_of_banks(z), source, target)
        if inverse:
            self.stream(z, target, True)
        for op in self.ops:
            op.apply(z, layout, False, self.last_mask)
        for op in self.post:
            op.apply(z, layout, False, self.last_mask)
        for op in reversed(self.ops):
            op.apply(z, layout, True, self.last_mask)
        if not inverse:
            self.stream(z, target, False)

    def advance(self, z, step, inverse=False):
        self.apply_pair(z, step, step + 1, inverse)

    def resources(self, steps=1):
        counts = {}
        sequence = list(zip(self.ops, self.stages, strict=True))
        for op, label in (
            sequence + [(op, "output copy") for op in self.post] + sequence[::-1]
        ):
            row = counts.setdefault(label, Counter())
            if isinstance(op, Local):
                x, cx, ccx, depth = profile(op.block)
                row.update(
                    X=x * self.n,
                    CNOT=cx * self.n,
                    Toffoli=ccx * self.n,
                    depth_bound=depth,
                )
            elif isinstance(op, Route):
                order = op.order
                n = self.n if order is None else np.count_nonzero(order >= 0)
                plane_fan = max(Counter(op.src).values())
                fan = (
                    1
                    if order is None
                    else max(np.bincount(order[order >= 0]), default=0)
                )
                row.update(CNOT=int(n * len(op.src)), depth_bound=int(fan * plane_fan))
            else:
                row.update(
                    X=sum(int(m).bit_count() for m in op.mask.ravel()), depth_bound=1
                )
        schedule = layers(self.shape)
        swaps = sum(map(len, schedule)) * self.pw
        counts["population streaming"] = Counter(
            CNOT=3 * swaps, depth_bound=3 * len(schedule)
        )
        total = sum(counts.values(), Counter())
        return dict(
            cells=self.n,
            fractional_bits=self.k,
            steps=steps,
            population_word_bits=self.pw,
            one_bank_qubits=self.n * self.bank,
            work_qubits=(self.cursor + self.scratch - 2 * self.bank) * self.n,
            logical_qubits=(self.cursor + self.scratch + (steps - 1) * self.bank)
            * self.n,
            full_output_bits=self.n * self.bank,
            timestep_word_swaps_decomposed=swaps,
            per_step=dict(total),
            total={k: steps * v for k, v in total.items()},
            per_step_by_stage=counts,
        )
