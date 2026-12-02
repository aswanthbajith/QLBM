"""Clean reversible fixed-point polynomial equilibrium, no lookup tables.
CDKM addition, signed shift-and-add products, and integer common denominators.
Products are rounded to nearest tick (ties toward +infinity). Input P/alpha,u
at S=2**k; output numerators at 72*S (D3Q19) or 8*S (D3Q7).
"""

import numpy as np
from qlbm.multiphase.kernels.moments import Circuit
from qlbm.multiphase.lattice import C19, C7


class Equilibrium(Circuit):
    def __init__(self, k=40, phase=False, compact=False):
        if not 16 <= k <= 48:
            raise ValueError("fractional precision 16..48")
        self.k = k
        self.S = 1 << k
        self.phase = phase
        self.c = C7 if phase else C19
        self.compact = compact
        # Conservative reference widths, or proven tighter domain-specific widths.
        if compact:
            wp, wv = k + 2, k - 1
            wprod = k if phase else k - 2
            ow = k + 3 if phase else k + 7
            W = wp + wv + 1 if phase else 2 * wv + 1
        else:
            wp = wv = wprod = k + 3
            ow = k + 11
            W = 2 * wp + 1
        super().__init__([wp] + [wv] * 3, [ow] * len(self.c))
        self.scale = (8 if phase else 72) * self.S
        tmp = self.alloc(W)
        acc = self.alloc(W)
        carry = self.alloc(1)[0]
        p, *u = self.ins

        def product(a, b, dst):
            start = len(self.g)
            self.const(self.S // 2, acc)
            for j, ctrl in enumerate(b):
                target = acc[j:]
                ext = (a + [a[-1]] * len(target))[: len(target)]
                pairs = list(zip(ext, tmp[: len(target)]))
                for x, t in pairs:
                    if x == ctrl:
                        self.cx(x, t)
                    else:
                        self.ccx(ctrl, x, t)
                self.add(tmp[: len(target)], target, carry, subtract=j == len(b) - 1)
                for x, t in reversed(pairs):
                    if x == ctrl:
                        self.cx(x, t)
                    else:
                        self.ccx(ctrl, x, t)
            comp = self.g[start:].copy()
            for x, t in zip(acc[k : k + len(dst)], dst):
                self.cx(x, t)
            self.g.extend(comp[::-1])

        def weighted(a, dst, coef):
            for j in range(abs(coef).bit_length()):
                if abs(coef) >> j & 1:
                    self.add_word(
                        a, dst[j:], tmp[: len(dst) - j], carry, subtract=coef < 0
                    )

        start = len(self.g)
        if phase:
            products = [self.alloc(wprod) for _ in range(3)]
            for x, dst in zip(u, products):
                product(p, x, dst)
        else:
            ij = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
            products = [self.alloc(wprod) for _ in ij]
            for (i, j), dst in zip(ij, products):
                product(u[i], u[j], dst)
        comp = self.g[start:].copy()
        for c, dst in zip(self.c, self.outs):
            c = list(map(int, c))
            n = sum(v != 0 for v in c)
            if phase:
                weighted(p, dst, 2 if n == 0 else 1)
                for i in range(3):
                    weighted(products[i], dst, 4 * c[i])
            else:
                mult = {0: 12, 1: 2, 2: 1}[n]
                weighted(p, dst, 2 * mult)
                for i in range(3):
                    weighted(u[i], dst, 6 * mult * c[i])
                for r, (i, j) in enumerate(ij):
                    coef = 9 * c[i] * c[j] * (1 if i == j else 2) - (3 if i == j else 0)
                    weighted(products[r], dst, mult * coef)
        self.g.extend(comp[::-1])
        self.finish()

    def domain(self, v):
        v = np.asarray(v, np.int64)
        if v.ndim != 2 or v.shape[1] != 4 or len(v) == 0:
            raise ValueError("input shape")
        if np.any(v[:, 1:] <= -self.S // 4) or np.any(v[:, 1:] >= self.S // 4):
            raise ValueError("velocity outside (-.25,.25)")
        if self.phase:
            if np.any(v[:, 0] < -1) or np.any(v[:, 0] > self.S + 1):
                raise ValueError("phase range")
        elif np.any(v[:, 0] <= -2 * self.S) or np.any(v[:, 0] >= 2 * self.S):
            raise ValueError("pressure range")
        return v

    def evaluate(self, values, verify=True):
        return super().evaluate(self.domain(values), verify)

    def reference(self, values):
        S = self.S
        out = []
        for p, x, y, z in self.domain(values).tolist():
            u = [x, y, z]
            r = lambda a, b: (a * b + S // 2) // S
            row = []
            for c in self.c.tolist():
                n = sum(v != 0 for v in c)
                if self.phase:
                    row.append(
                        (2 if n == 0 else 1) * p
                        + 4 * sum(ci * r(p, ui) for ci, ui in zip(c, u))
                    )
                else:
                    sq = sum(r(v, v) for v in u)
                    cu2 = sum(c[i] ** 2 * r(u[i], u[i]) for i in range(3)) + 2 * sum(
                        c[i] * c[j] * r(u[i], u[j]) for i, j in ((0, 1), (0, 2), (1, 2))
                    )
                    row.append(
                        {0: 12, 1: 2, 2: 1}[n]
                        * (
                            2 * p
                            + 6 * sum(ci * ui for ci, ui in zip(c, u))
                            + 9 * cu2
                            - 3 * sq
                        )
                    )
            out.append(row)
        return np.array(out, np.int64)

    def compute(self, p, u):
        if (
            u.shape != (3,) + p.shape
            or not np.isfinite(p).all()
            or not np.isfinite(u).all()
        ):
            raise ValueError("nonfinite/shape")
        if np.any(abs(u) >= 0.25) or (
            np.any(p < -1 / self.S) or np.any(p > 1 + 1 / self.S)
            if self.phase
            else np.any(abs(p) >= 2)
        ):
            raise ValueError("floating input outside validated domain")
        v = np.rint(np.concatenate((p[None], u)).reshape(4, -1).T * self.S).astype(
            np.int64
        )
        return (self.evaluate(v, verify=False).T / self.scale).reshape(
            len(self.c), *p.shape
        )
