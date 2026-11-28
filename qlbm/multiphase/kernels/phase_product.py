"""Reversible signed fixed-point D3Q7 phase-source product; basis-gate simulator."""

import numpy as np
from functools import lru_cache


class Product:
    def __init__(self, k=48):
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= 60:
            raise ValueError("fractional precision must be between 1 and 60 bits")
        self.k = int(k)
        w = k + 2
        self.width = w
        n = 2 * w
        self.size = 0
        self.gates = []

        def word(length):
            start = self.size
            self.size += length
            return list(range(start, self.size))

        self.inputs = [word(w), word(w)]
        self.outputs = [word(w), word(w)]
        product = word(n)
        tmp = word(n)
        carry = word(1)[0]

        def add(a, b, subtract=False):
            gates = []
            for j, (x, y) in enumerate(zip(a, b)):
                c = a[j - 1] if j else carry
                gates.extend([(y, x, -1), (c, x, -1), (x, c, y)])
            for j in reversed(range(len(a))):
                x, y = a[j], b[j]
                c = a[j - 1] if j else carry
                gates.extend([(x, c, y), (c, x, -1), (y, c, -1)])
            self.gates.extend(reversed(gates) if subtract else gates)

        a, b = self.inputs
        for j, control in enumerate(b):
            length = n - j
            load = [(tmp[t], control, a[min(t, w - 1)]) for t in range(length)]
            self.gates.extend(load)
            add(tmp[:length], product[j:], subtract=j == w - 1)
            self.gates.extend(reversed(load))
        # Add half an output tick, then take the signed high word.
        self.gates.append((tmp[k - 1], -1, -1))
        add(tmp, product)
        self.gates.append((tmp[k - 1], -1, -1))
        arithmetic = self.gates.copy()
        high = product[k : k + w]
        self.gates.extend((o, v, -1) for o, v in zip(self.outputs[0], high))
        add(high, self.outputs[1], subtract=True)
        self.gates.extend(reversed(arithmetic))

    def execute(self, a, b, check=False):
        a, b = np.broadcast_arrays(a, b)
        shape = a.shape
        if (
            not a.size
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or np.max(np.abs(a)) > 1
            or np.max(np.abs(b)) >= 1.99
        ):
            raise ValueError(
                "expected finite normal in [-1,1] and sharpening magnitude below 1.99"
            )
        s = 1 << self.k
        wires = [0] * self.size
        count = a.size
        mask = (1 << count) - 1
        for word, values in zip(self.inputs, (a, b)):
            ticks = np.rint(values.ravel() * s).astype(np.int64)
            limit = 1 << (len(word) - 1)
            if np.any(ticks < -limit) or np.any(ticks >= limit):
                raise ValueError("quantized input outside signed word range")
            for bit, wire in enumerate(word):
                wires[wire] = int.from_bytes(
                    np.packbits((ticks >> bit) & 1, bitorder="little").tobytes(),
                    "little",
                )
        before = wires.copy() if check else None
        for target, x, y in self.gates:
            wires[target] ^= (
                mask if x < 0 else wires[x] if y < 0 else wires[x] & wires[y]
            )
        if check:
            outputs = set(sum(self.outputs, []))
            if any(i not in outputs and v != before[i] for i, v in enumerate(wires)):
                raise ArithmeticError("changed input or dirty arithmetic workspace")
        result = []
        for word in self.outputs:
            ticks = np.zeros(count, np.int64)
            for j, wire in enumerate(word):
                bits = np.unpackbits(
                    np.frombuffer(
                        wires[wire].to_bytes((count + 7) // 8, "little"), dtype=np.uint8
                    ),
                    bitorder="little",
                )[:count]
                ticks += bits.astype(np.int64) * (
                    (-1 if j == len(word) - 1 else 1) << j
                )
            result.append(ticks.reshape(shape))
        return result


@lru_cache(maxsize=1)
def circuit():
    return Product()


def phase_source(normal, sharpening, check=False):
    normal, sharpening = np.asarray(normal), np.asarray(sharpening)
    if normal.ndim < 1 or normal.shape[0] != 3 or normal.shape[1:] != sharpening.shape:
        raise ValueError(
            "expected three normal components and one sharpening value per spatial site"
        )
    positive, negative = circuit().execute(normal, sharpening, check)
    out = np.zeros((7, *normal.shape[1:]))
    out[1::2] = positive / (8 * (1 << circuit().k))
    out[2::2] = negative / (8 * (1 << circuit().k))
    return out
