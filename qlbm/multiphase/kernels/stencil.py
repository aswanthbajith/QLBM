"""Reversible D3Q19 differential stencils. Host gathers edge-extended samples.
Input fixed point scale S; outputs exact integer numerators at 12*S and 6*S.
Logical X/CX/CCX, no numerical lookup or host weighted summation.
"""

import numpy as np
from qlbm.multiphase.kernels.moments import Circuit
from qlbm.multiphase.lattice import C19
from qlbm.multiphase.lattice import neighbors


class Stencil(Circuit):
    def __init__(self, k=48, laplacian=True, compact=False):
        if not 16 <= k <= 48:
            raise ValueError("fractional bits 16..48")
        self.k = k
        self.S = 1 << k
        self.laplacian = laplacian
        self.compact = compact
        # Samples in [-2,2); output absolute bound <=96*S.
        w = k + 2
        ow = k + 8
        # Compact general-domain variant: |G_d| <= 24*S, |L| <= 96*S.
        widths = (
            ([k + 6] * 3 + ([ow] if laplacian else []))
            if compact
            else [ow] * (4 if laplacian else 3)
        )
        super().__init__([w] * 19, widths)
        tmp = self.alloc(max(widths))
        carry = self.alloc(1)[0]

        def weighted(src, dst, n):
            for j in range(abs(n).bit_length()):
                if (abs(n) >> j) & 1:
                    self.add_word(
                        src, dst[j:], tmp[: len(dst) - j], carry, subtract=n < 0
                    )

        for i, c in enumerate(C19.tolist()):
            nz = sum(v != 0 for v in c)
            m = {0: 0, 1: 2, 2: 1}[nz]
            for d in range(3):
                weighted(self.ins[i], self.outs[d], m * c[d])
            if laplacian:
                weighted(self.ins[i], self.outs[3], m if nz else -24)
        self.finish()

    def domain(self, v):
        v = np.asarray(v)
        if (
            v.ndim != 2
            or v.shape[1] != 19
            or not len(v)
            or not np.issubdtype(v.dtype, np.signedinteger)
        ):
            raise ValueError("19 signed integer samples required")
        if np.any(v < -2 * self.S) or np.any(v >= 2 * self.S):
            raise ValueError("sample outside fixed-point domain")
        return v.astype(np.int64, copy=False)

    def evaluate(self, v, verify=True):
        return super().evaluate(self.domain(v), verify)

    def reference(self, v):
        v = self.domain(v)
        c = C19.astype(np.int64)
        m = np.array(
            [0 if not np.any(x) else 2 if np.count_nonzero(x) == 1 else 1 for x in c],
            np.int64,
        )
        cols = [m[:, None] * c]
        if self.laplacian:
            l = m.copy()
            l[0] = -24
            cols.append(l[:, None])
        return v @ np.concatenate(cols, axis=1)

    def compute(self, a):
        a = np.asarray(a, float)
        if a.ndim != 3 or not np.isfinite(a).all() or np.any(a < -2) or np.any(a >= 2):
            raise ValueError("3D finite field in [-2,2) required")
        v = np.rint(neighbors(a).reshape(19, -1).T * self.S).astype(np.int64)
        out = self.evaluate(v, verify=False).T.reshape(len(self.outs), *a.shape)
        return out[:3] / (12 * self.S), out[3] / (
            6 * self.S
        ) if self.laplacian else None
