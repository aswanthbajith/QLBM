"""Reversible fixed-point double-well and Allen-Cahn polynomials.
B=round(A*(S-A)/S), C=round(B*(S/2-A)/S); rational coefficients
retain a common denominator. No precomputed field lookup.
"""

from fractions import Fraction
from math import lcm
import numpy as np
from qlbm.multiphase.kernels.moments import Circuit


class InterfacePolynomial(Circuit):
    def __init__(self, k=48, xi=3.0, compact=False, lap_den=1):
        if not 24 <= k <= 48:
            raise ValueError("fractional precision 24..48")
        self.k = k
        self.S = S = 1 << k
        self.xi = Fraction(str(xi))
        self.lap_den = lap_den
        if lap_den not in (1, 6):
            raise ValueError("Laplacian denominator must be 1 or 6")
        if not 1 <= self.xi <= 8:
            raise ValueError("interface width outside [1,8]")
        c = 48 / self.xi
        d = 3 * self.xi / (2 * lap_den)
        self.den = lcm(c.denominator, d.denominator)
        self.coeff = (int(c * self.den), -int(d * self.den))
        ow = k + max(abs(n) for n in self.coeff).bit_length() + 5 + (lap_den == 6) * 2
        if compact is None:
            compact = ow > 62
        self.compact = compact
        if compact:
            ow = (
                k
                + (abs(self.coeff[0]) + 5 * lap_den * abs(self.coeff[1])).bit_length()
                + 1
            )
        if ow > 62:
            raise ValueError("coefficient domain exceeds signed output width")
        w = k + 2
        lw = k + 4 + (lap_den == 6) * 2
        W = 2 * w + 1
        super().__init__([w, lw], ([k, k - 2, ow] if compact else [w, w, ow]))
        a, L = self.ins
        B, C, M = self.outs
        tmp = self.alloc(W)
        acc = self.alloc(W)
        carry = self.alloc(1)[0]
        factor = self.alloc(w)

        def product(x, y, dst):
            aacc = acc[: len(x) + len(y) + 1] if compact else acc
            start = len(self.g)
            self.const(S // 2, aacc)
            for j, ctrl in enumerate(y):
                target = aacc[j:]
                ext = (x + [x[-1]] * len(target))[: len(target)]
                pairs = list(zip(ext, tmp[: len(target)]))
                for b, t in pairs:
                    self.ccx(ctrl, b, t) if b != ctrl else self.cx(b, t)
                self.add(tmp[: len(target)], target, carry, subtract=j == len(y) - 1)
                for b, t in reversed(pairs):
                    self.ccx(ctrl, b, t) if b != ctrl else self.cx(b, t)
            comp = self.g[start:].copy()
            for x, t in zip(aacc[k : k + len(dst)], dst):
                self.cx(x, t)
            self.g.extend(comp[::-1])

        def factor_product(const, x, dst):
            f = factor[: k + 1] if compact and const == S // 2 else factor
            start = len(self.g)
            self.const(const, f)
            self.add_word(a, f, tmp[: len(f)], carry, subtract=True)
            comp = self.g[start:].copy()
            product(x, f, dst)
            self.g.extend(comp[::-1])

        factor_product(S, a, B)
        factor_product(S // 2, B, C)
        for src, coef in zip((C, L), self.coeff):
            for j in range(abs(coef).bit_length()):
                if abs(coef) >> j & 1:
                    self.add_word(
                        src, M[j:], tmp[: len(M) - j], carry, subtract=coef < 0
                    )
        self.finish()

    def domain(self, v):
        v = np.asarray(v)
        if (
            v.ndim != 2
            or v.shape[1] != 2
            or not len(v)
            or not np.issubdtype(v.dtype, np.signedinteger)
        ):
            raise ValueError("two integer fields required")
        eps = max(1, int(np.ceil(1e-10 * self.S)))
        if (
            np.any(v[:, 0] < -eps)
            or np.any(v[:, 0] > self.S + eps)
            or np.any(v[:, 1] < -5 * self.lap_den * self.S)
            or np.any(v[:, 1] > 5 * self.lap_den * self.S)
        ):
            raise ValueError("phase or Laplacian outside domain")
        return v.astype(np.int64, copy=False)

    def evaluate(self, v, verify=True):
        return super().evaluate(self.domain(v), verify)

    def reference(self, v):
        S = self.S
        out = []
        for a, l in self.domain(v).tolist():
            b = (a * (S - a) + S // 2) // S
            c = (b * (S // 2 - a) + S // 2) // S
            out.append((b, c, self.coeff[0] * c + self.coeff[1] * l))
        return np.array(out, np.int64)

    def compute(self, a, lap, sigma):
        a, lap = np.asarray(a, float), np.asarray(lap, float)
        if (
            a.shape != lap.shape
            or not np.isfinite(a).all()
            or not np.isfinite(lap).all()
            or np.any(a < -1e-10)
            or np.any(a > 1 + 1e-10)
            or np.any(abs(lap) > 5)
            or not np.isfinite(sigma)
            or sigma < 0
        ):
            raise ValueError("invalid physical inputs")
        v = np.rint(np.stack((a, lap * self.lap_den)).reshape(2, -1).T * self.S).astype(
            np.int64
        )
        b, c, m = self.evaluate(v, verify=False).T.reshape(3, *a.shape)
        return m * (sigma / (self.den * self.S)), b * (4 / (float(self.xi) * self.S))
