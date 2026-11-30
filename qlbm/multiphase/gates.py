"""Clean CDKM-based word operations. Gate order is (target, control, control)."""

from functools import lru_cache
from qlbm.multiphase.kernels.moments import Circuit


def _copy(c, src, dst):
    for a, b in zip(src, dst, strict=True):
        c.cx(a, b)


def _extract(c, src):
    """XOR a result into the output, then return every borrowed wire to zero."""
    calculation = c.g.copy()
    _copy(c, src, c.outs[0])
    c.g.extend(reversed(calculation))
    c.finish()
    return c


@lru_cache(maxsize=256)
def combination(width, coefficients):
    """Modular sum of signed integer multiples. Inputs and output are distinct."""
    c = Circuit([width] * len(coefficients), [width])
    c.integer_spec = ("linear", coefficients)
    tmp = c.alloc(width)
    carry = c.alloc(1)[0]
    out = c.outs[0]
    for src, coefficient in zip(c.ins, coefficients, strict=True):
        for j in range(abs(coefficient).bit_length()):
            if (abs(coefficient) >> j) & 1 and j < width:
                c.add_word(src, out[j:], tmp[: width - j], carry, coefficient < 0)
    c.finish()
    return c


def _baugh_wooley(circuit, width, k, rounding_bias):
    """Accumulate complemented signed partial products modulo 2**(k+width)."""
    if not 1 <= k < width:
        raise ValueError("require 1 <= fractional bits < word width")
    a, b = circuit.ins
    acc = circuit.alloc(k + width)
    temp = circuit.alloc(min(len(acc), width + 2))
    carry = circuit.alloc(1)[0]
    # Complement the single-sign partials. Their bias is 2**w - 2**(2*w-1).
    # The second power vanishes modulo 2**(w+k). Include nearest rounding.
    circuit.const((1 << width) + rounding_bias, acc)
    for j, control in enumerate(b):
        dst = acc[j : j + width + 2]
        start = len(circuit.g)
        for i, (bit, work) in enumerate(zip(a, temp[: len(dst)])):
            circuit.ccx(bit, control, work)
            if (i == width - 1) != (j == width - 1):
                circuit.x(work)
        load = circuit.g[start:].copy()
        circuit.add(temp[: len(dst)], dst, carry)
        circuit.g.extend(reversed(load))
    return acc, temp


@lru_cache(maxsize=32)
def product(width, k, with_tie=False, *, compact=False, floor=False):
    """Signed rounded product, optionally exporting the exact halfway flag."""
    c = Circuit([width, width], [width, 2] if with_tie else [width])
    a, b = c.ins
    if with_tie and floor:
        raise ValueError("halfway flags require nearest rounding")
    bias = 0 if floor else 1 << (k - 1)
    c.integer_spec = (
        "product_floor" if floor else "product_tie" if with_tie else "product",
        k,
    )
    if compact:
        acc, temp = _baugh_wooley(c, width, k, bias)
    else:
        acc = c.alloc(2 * width)
        temp = c.alloc(len(acc))
        carry = c.alloc(1)[0]
        c.const(bias, acc)
        for j, ctrl in enumerate(b):
            dst = acc[j:]
            src = (a + [a[-1]] * len(dst))[: len(dst)]
            pairs = list(zip(src, temp[: len(dst)], strict=True))
            for s, t in pairs:
                c.ccx(s, ctrl, t)
            c.add(temp[: len(dst)], dst, carry, subtract=j == width - 1)
            for s, t in reversed(pairs):
                c.ccx(s, ctrl, t)
    if not with_tie:
        return _extract(c, acc[k : k + width])
    # acc already contains a half-ulp bias. Its low k bits vanish exactly on a tie.
    calculation = c.g.copy()
    _copy(c, acc[k : k + width], c.outs[0])
    flag = c.outs[1][0]
    for bit in acc[:k]:
        c.x(bit)
    if k == 1:
        c.cx(acc[0], flag)
    else:
        prefix = acc[0]
        start = len(c.g)
        for j in range(1, k - 1):
            c.ccx(prefix, acc[j], temp[j - 1])
            prefix = temp[j - 1]
        chain = c.g[start:].copy()
        c.ccx(prefix, acc[k - 1], flag)
        c.g.extend(reversed(chain))
    for bit in acc[:k]:
        c.x(bit)
    c.g.extend(reversed(calculation))
    c.finish()
    return c


@lru_cache(maxsize=192)
def scale_by(width, k, ticks):
    """Constant signed-digit multiplication; ties round toward +infinity."""
    c = Circuit([width], [width])
    c.integer_spec = ("scale", k, ticks)
    acc = c.alloc(width + max(k, abs(ticks).bit_length()) + 2)
    tmp = c.alloc(len(acc))
    carry = c.alloc(1)[0]
    c.const(1 << (k - 1), acc)
    coefficient, j = abs(ticks), 0
    while coefficient:
        if coefficient & 1:
            digit = 2 - (coefficient % 4)
            dst = acc[j:]
            c.add_word(
                c.ins[0], dst, tmp[: len(dst)], carry, (ticks < 0) != (digit < 0)
            )
            coefficient -= digit
        coefficient //= 2
        j += 1
    return _extract(c, acc[k : k + width])


@lru_cache(maxsize=64)
def rounded_shift(width, k, shift):
    """Clean XOR of floor((x+2**(shift-1))/2**shift) for a signed word."""
    if not 1 <= shift <= k < width:
        raise ValueError("require 1 <= shift <= fractional bits < word width")
    c = Circuit([width], [width])
    c.integer_spec = ("scale", k, 1 << (k - shift))
    src, out = c.ins[0], c.outs[0]
    high = src[shift:]
    _copy(c, high + [src[-1]] * shift, out)
    # Dropping low bits gives floor for negative inputs as well. The top
    # discarded bit supplies a conditional +1, including halfway ties.
    carry = src[shift - 1]
    c.cx(carry, out[0])
    ladder = []
    for bit, extra in zip(high, c.alloc(len(high)), strict=True):
        c.ccx(carry, bit, extra)
        ladder.append(c.g[-1])
        carry = extra
        place = len(ladder)
        if place < len(high):
            c.cx(carry, out[place])
    # Once the original sign was included in the carry, further sign copies
    # produce the same carry. This includes a negative value rounding to zero.
    for dest in out[len(high) :]:
        c.cx(carry, dest)
    c.g.extend(reversed(ladder))
    c.finish()
    return c


@lru_cache(maxsize=16)
def split_word(width):
    """XOR a signed impulse onto its selected side and zero onto the other."""
    c = Circuit([1, width], [width, width])
    c.integer_spec = ("split_word",)
    flag, src = c.ins
    left, right = c.outs
    for bit, lbit, rbit in zip(src, left, right, strict=True):
        c.cx(lbit, rbit)
        c.ccx(flag[0], bit, lbit)
        c.cx(lbit, rbit)
        c.cx(bit, rbit)
    c.finish()
    return c


@lru_cache(maxsize=16)
def divide(width, k, *, truncate=False):
    """Signed numerator and positive denominator. Nearest, ties away from zero.

    The mathematical range is |round(A*2**k/D)| < 2**(width-1).
    The sign and every subtract/restore decision are uncomputed.
    """
    c = Circuit([width, width], [width])
    numerator, denominator = c.ins
    c.integer_spec = ("divide_truncated" if truncate else "divide", k)
    sign = numerator[-1]
    magnitude, quotient = c.alloc(width), c.alloc(width)
    remainder = c.alloc(2 * width + 2)
    tmp, carry = c.alloc(len(remainder)), c.alloc(1)[0]
    for a, m in zip(numerator, magnitude, strict=True):
        c.cx(a, m)
        c.cx(sign, m)
    c.cx(sign, tmp[0])
    c.add(tmp[:width], magnitude, carry)
    c.cx(sign, tmp[0])
    _copy(c, magnitude, remainder[k : k + width])
    if not truncate:
        c.add_word(denominator[1:], remainder, tmp, carry)
    for j in reversed(range(width)):
        dst = remainder[j : j + width + 2]
        c.add_word(denominator, dst, tmp[: len(dst)], carry, subtract=True)
        decision = quotient[j]
        c.cx(dst[-1], decision)
        for a, t in zip(denominator, tmp):
            c.ccx(decision, a, t)
        c.add(tmp[: len(dst)], dst, carry)
        for a, t in zip(denominator, tmp):
            c.ccx(decision, a, t)
        c.x(decision)
    for bit in quotient:
        c.cx(sign, bit)
    c.cx(sign, tmp[0])
    c.add(tmp[:width], quotient, carry)
    c.cx(sign, tmp[0])
    return _extract(c, quotient)


@lru_cache(maxsize=16)
def choose(width):
    c = Circuit([1, width, width], [width])
    flag, yes, no = c.ins
    c.integer_spec = ("choose",)
    for a, b, out in zip(yes, no, c.outs[0], strict=True):
        c.cx(b, out)
        c.ccx(flag[0], b, out)
        c.ccx(flag[0], a, out)
    c.finish()
    return c


@lru_cache(maxsize=1)
def boolean_or():
    c = Circuit([1, 1], [1])
    a, b = c.ins[0][0], c.ins[1][0]
    c.integer_spec = ("or",)
    out = c.outs[0][0]
    c.cx(a, out)
    c.cx(b, out)
    c.ccx(a, b, out)
    c.finish()
    return c
