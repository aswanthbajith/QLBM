"""Exact signed fixed-point gravity, half-force velocity and D3Q19 source.
Clean-output reversible arithmetic; no arithmetic LUT.
Inputs use S=2**k, velocities 2*S (exact half), source 12*S.
"""

import numpy as np
from qlbm.multiphase.kernels.moments import Circuit
from qlbm.multiphase.lattice import C19, W19, CS2


class Force(Circuit):
    def __init__(self, k, gravity=None):
        if not 16 <= k <= 50:
            raise ValueError("precision 16..50")
        self.k = k
        self.S = 1 << k
        self.gravity = gravity
        self.G = None if gravity is None else round(gravity * self.S)
        w = k + 2
        ow = k + 4
        # j, non-gravity acceleration (first stage), or j, base acceleration, viscous correction (second stage)
        super().__init__(
            [w] * (6 if gravity is not None else 9),
            [ow] * (6 if gravity is not None else 25),
        )
        tmp = self.alloc(ow)
        carry = self.alloc(1)[0]
        work = self.alloc(ow)
        j = self.ins[:3]
        a = self.ins[3:6]

        def cp(src, dst):
            for x, y in zip(src + [src[-1]] * (len(dst) - len(src)), dst):
                self.cx(x, y)

        def add(src, dst, sub=False):
            self.add_word(src, dst, tmp[: len(dst)], carry, sub)

        for d in range(3):
            start = len(self.g)
            cp(a[d], work)
            if gravity is not None and d == 2:
                self.const(self.G, tmp)
                self.add(tmp, work, carry, True)
                self.const(self.G, tmp)
            elif gravity is None:
                add(self.ins[6 + d], work)
            comp = self.g[start:].copy()
            cp(work, self.outs[d])
            self.g.extend(comp[::-1])
            # (2j + A) / (2S), exact even for negative odd acceleration ticks.
            cp(j[d], self.outs[3 + d][1:])
            add(self.outs[d], self.outs[3 + d])
        if gravity is None:
            assert np.allclose(12 * W19 / CS2, np.rint(12 * W19 / CS2))
            for i, c in enumerate(C19):
                # cardinal 2, diagonal 1; rest source is zero.
                shift = 1 if np.count_nonzero(c) == 1 else 0
                for d, sgn in enumerate(c):
                    if sgn:
                        add(self.outs[d], self.outs[6 + i][shift:], sgn < 0)
        self.finish()

    def reference(self, values):
        v = np.asarray(values, np.int64)
        j = v[:, :3]
        a = v[:, 3:6].copy()
        if self.G is not None:
            a[:, 2] -= self.G
        else:
            a += v[:, 6:9]
        u = 2 * j + a
        if self.G is not None:
            return np.column_stack([a, u])
        return np.column_stack(
            [a, u, (a @ C19.T) * np.rint(12 * W19 / CS2).astype(np.int64)]
        )

    def evaluate(self, values, verify=True):
        v = np.asarray(values, np.int64)
        # Each input magnitude <1; output worst case |2j+A|<4, source <4, safely fits k+4.
        if np.any(v >= self.S) or np.any(v <= -self.S):
            raise ValueError("force input outside validated range (-1,1)")
        if self.G is not None and abs(self.G) >= self.S:
            raise ValueError("gravity outside range")
        return super().evaluate(v, verify)

    def compute(self, j, a, visc=None):
        arr = [j, a] if visc is None else [j, a, visc]
        v = np.rint(np.concatenate(arr).reshape(len(arr) * 3, -1).T * self.S).astype(
            np.int64
        )
        o = self.evaluate(v, verify=False).T.reshape(-1, *j.shape[1:])
        return (
            o[:3] / self.S,
            o[3:6] / (2 * self.S),
            None if self.G is not None else o[6:] / (12 * self.S),
        )
