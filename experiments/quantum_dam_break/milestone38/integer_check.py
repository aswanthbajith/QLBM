"""Numerical specification for checking every local gate block and word narrowing.

The circuit execution path never imports this file. Python integers retain full
intermediate products. Routing is evaluated with ordinary grid indexing. The
independently written floating-point implementation checks the fluid equations.
"""

import numpy as np
from milestone28.arithmetic import JointMacros
from milestone34.arithmetic import Equilibrium
from milestone37.circuit import ConnectedInterface
from .network import Local, Route, unpack, pack
from .reference import C, pull


def read_word(z, ids, n):
    val = unpack(z[list(ids)], n)
    return -val if len(ids) == 1 else val


def check_range(values, width):
    lo, hi = (0, 2) if width == 1 else (-(1 << (width - 1)), 1 << (width - 1))
    if np.any(values < lo) or np.any(values >= hi):
        raise OverflowError(
            f"{width}-bit word: observed [{values.min()}, {values.max()}]"
        )


def spec(block, v):
    item = getattr(block, "integer_spec", None)
    if item:
        a = v.astype(object).T
        if item[0] == "linear":
            out = sum(c * x for c, x in zip(item[1], a, strict=True))
        elif item[0] in ("product", "product_tie", "product_floor"):
            s = 1 << item[1]
            raw = a[0] * a[1]
            out = (raw + (0 if item[0] == "product_floor" else s // 2)) // s
            if item[0] == "product_tie":
                return np.column_stack((out, raw % s == s // 2))
        elif item[0] == "scale":
            s = 1 << item[1]
            out = (a[0] * item[2] + s // 2) // s
        elif item[0] in ("divide", "divide_truncated"):
            if np.any(a[1] <= 0):
                raise ZeroDivisionError("nonpositive denominator")
            bias = 0 if item[0] == "divide_truncated" else a[1] // 2
            out = np.sign(a[0]) * ((abs(a[0]) * (1 << item[1]) + bias) // a[1])
        elif item[0] == "split_word":
            return np.column_stack((np.where(a[0], a[1], 0), np.where(a[0], 0, a[1])))
        elif item[0] == "choose":
            out = np.where(a[0] != 0, a[1], a[2])
        elif item[0] == "or":
            out = a[0] | a[1]
        else:
            raise ValueError(item)
        return out[:, None]
    if isinstance(block, JointMacros):
        alpha, p = v[:, 19:].sum(axis=1), v[:, :19].sum(axis=1)
        s = block.S if hasattr(block, "S") else 1 << block.moments.k
        mats = [
            (lo * s + alpha.astype(object) * (hi - lo) + s // 2) // s
            for lo, hi in block.materials.coefficients
        ]
        return np.column_stack((alpha, p, v[:, :19] @ C, *mats))
    if isinstance(block, Equilibrium):
        block.domain(v)
    if isinstance(block, ConnectedInterface):
        block.domain(v)
    return block.reference(v)


def block_reference(program, ticks):
    """Return exact output ticks and the global limiter flag, with overflow checks."""
    z = program.bits(1)
    program.initialize(z, ticks)
    for index, op in enumerate(program.ops):
        for ids, width in program.narrow_checks.get(index, ()):
            check_range(read_word(z, ids, program.n), width)
        if isinstance(op, Local):
            block = op.block
            start = 0
            inputs = []
            for width in block.input_widths:
                inputs.append(read_word(z, op.wires[start : start + width], program.n))
                start += width
            result = spec(block, np.column_stack(inputs))
            for column, width in zip(result.T, block.output_widths, strict=True):
                check_range(column, width)
                ids = op.wires[start : start + width]
                z[ids] = pack(np.asarray(column, np.int64), width)
                start += width
        elif isinstance(op, Route):
            if op.order is None:
                z[op.dst] ^= z[op.src]
            else:
                raw = np.unpackbits(z[op.src].view(np.uint8), axis=1, bitorder="little")
                dst = np.zeros_like(raw)
                ok = np.flatnonzero(op.order >= 0)
                dst[:, ok] = raw[:, op.order[ok]]
                z[op.dst] ^= np.ascontiguousarray(
                    np.packbits(dst, axis=1, bitorder="little")
                ).view("<u8")
        else:
            z[op.dst] ^= op.mask
    for ids, width in program.narrow_checks.get(len(program.ops), ()):
        check_range(read_word(z, ids, program.n), width)
    out = np.stack([read_word(z, op.src, program.n) for op in program.post]).reshape(
        26, *program.shape
    )
    flag = read_word(z, program.limiter_flag, program.n)
    if np.any(flag != flag[0]):
        raise AssertionError("global limiter decision differs across cells")
    return np.concatenate((pull(out[:19], C), pull(out[19:], C[:7]))), bool(flag[0])
