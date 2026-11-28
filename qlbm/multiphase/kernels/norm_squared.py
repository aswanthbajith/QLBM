"""Standalone exact gradient-norm-squared and threshold oracle.
Input G_d at 12*S (M35 stencil numerators); integer N=sum G_d**2
is retained in two limbs at scale (12*S)**2. No low-precision squaring.
Threshold flag is exactly N > floor((12*S/10**10)**2). No square root.
This circuit is not used in the M36 evolution.
"""

import numpy as np
from qlbm.multiphase.kernels.moments import Circuit


class GradientNormSquared(Circuit):
    def __init__(self, k=48):
        if not 24 <= k <= 48:
            raise ValueError("fractional bits 24..48")
        self.k = k
        self.S = 1 << k
        w = k + 4
        W = 2 * w + 2
        self.low = W // 2
        self.cut = (12 * self.S) ** 2 // 10**20
        super().__init__([w] * 3, [self.low, W - self.low, 2])
        N = self.outs[0] + self.outs[1]
        flag = self.outs[2][0]
        tmp = self.alloc(W)
        carry = self.alloc(1)[0]
        for x in self.ins:
            for j, ctrl in enumerate(x):
                target = N[j:]
                ext = (x + [x[-1]] * len(target))[: len(target)]
                pairs = list(zip(ext, tmp[: len(target)]))
                for b, t in pairs:
                    self.ccx(ctrl, b, t) if b != ctrl else self.cx(b, t)
                self.add(tmp[: len(target)], target, carry, subtract=j == len(x) - 1)
                for b, t in reversed(pairs):
                    self.ccx(ctrl, b, t) if b != ctrl else self.cx(b, t)
        # N is nonnegative and bounded well inside the signed wide word.
        self.const(self.cut + 1, tmp)
        self.add(tmp, N, carry, subtract=True)
        self.x(flag)
        self.cx(N[-1], flag)
        self.add(tmp, N, carry)
        self.const(self.cut + 1, tmp)
        self.finish()

    def domain(self, v):
        v = np.asarray(v)
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not len(v)
            or not np.issubdtype(v.dtype, np.signedinteger)
            or np.any(v < -7 * self.S)
            or np.any(v > 7 * self.S)
        ):
            raise ValueError("gradient numerators outside phase domain")
        return v.astype(np.int64, copy=False)

    def evaluate(self, v, verify=True):
        return super().evaluate(self.domain(v), verify)

    def reference(self, v):
        out = []
        mask = (1 << self.low) - 1
        for g in self.domain(v).tolist():
            N = sum(x * x for x in g)
            lo = N & mask
            hi = N >> self.low
            if lo >= 1 << (self.low - 1):
                lo -= 1 << self.low
            out.append((lo, hi, int(N > self.cut)))
        return np.array(out, np.int64)

    def decode(self, z):
        mask = (1 << self.low) - 1
        return np.array(
            [
                ((int(hi) << self.low) | (int(lo) & mask)) / (12 * self.S) ** 2
                for lo, hi, _ in z
            ]
        ), z[:, 2].astype(bool)
