"""Reuse disjoint lifetimes of clean routing and public-constant wires within a timestep."""

from collections import defaultdict
from heapq import heappop, heappush

import numpy as np
from .network import Local, Route, SetBits


def _ports(op):
    if isinstance(op, Local):
        b = op.block
        return op.wires[: b.inputs], op.wires[b.inputs : b.inputs + b.outputs]
    if isinstance(op, Route):
        return op.src, op.dst
    return (), op.dst


def recycle_routes(t):
    """Finalize a compiled tape. Undo cheap word loads at their last use.

    Candidates have a unique initializing write and stable parents, and never
    depend on a different rematerialized load. The mirrored compute-copy-uncompute
    then reconstructs a released value before its reverse users need it.
    """
    if getattr(t, "closed_for_allocation", False):
        raise ValueError("workspace allocation already finalized")
    size = t.cursor
    final = len(t.ops)
    writers = np.zeros(size, np.int32)
    last_write = np.full(size, -1, np.int32)
    last_read = np.full(size, -1, np.int32)
    for i, op in enumerate(t.ops):
        sources, dests = _ports(op)
        np.add.at(writers, dests, 1)
        last_write[dests] = i
        if len(sources):
            last_read[sources] = i
    for i, guards in t.narrow_checks.items():
        for wires, _ in guards:
            ix = list(wires)
            last_read[ix] = np.maximum(last_read[ix], i)
    for op in t.post:
        last_read[op.src] = final
    for group in (*t.capillary_acceleration, *t.viscous_acceleration, t.limiter_flag):
        last_read[list(group)] = final

    selected = np.zeros(size, bool)
    starts = {}
    for i, op in enumerate(t.ops):
        if not isinstance(op, (SetBits, Route)):
            continue
        src, dst = _ports(op)
        end = int(last_read[dst].max())
        if end >= final or np.any(dst < 2 * t.bank) or np.any(writers[dst] != 1):
            continue
        if len(src) and (last_write[src] >= i).any():
            continue
        selected[dst] = True
        starts[i] = dst

    # A selected route can be computed from another selected route. The parent
    # must remain available until the child is cleaned, and same-time cleanup
    # must run child-first so the reverse pass restores parent-first.
    retire_at = {i: max(i, int(last_read[dst].max())) for i, dst in starts.items()}
    changed = True
    while changed:
        changed = False
        producer = {
            int(w): i for i, dst in starts.items() for w in dst
        }
        for child in sorted(starts, reverse=True):
            src, _ = _ports(t.ops[child])
            parents = {producer[int(w)] for w in src if int(w) in producer}
            for parent in parents:
                if retire_at[parent] < retire_at[child]:
                    retire_at[parent] = retire_at[child]
                    changed = True
        expired = [i for i, end in retire_at.items() if end >= final]
        if expired:
            for i in expired:
                selected[starts.pop(i)] = False
                retire_at.pop(i)
            changed = True

    retire = defaultdict(list)
    for i, end in retire_at.items():
        retire[end].append(i)
    for operations in retire.values():
        operations.sort(reverse=True)

    wire = np.full(size, -1, np.int32)
    kept = np.flatnonzero(~selected)
    wire[kept] = np.arange(len(kept))
    available = []
    top = len(kept)
    ops, stages, guards = [], [], {}

    def remap(op):
        if isinstance(op, Route):
            return Route(wire[op.src], wire[op.dst], op.order)
        if isinstance(op, SetBits):
            return SetBits(wire[op.dst], op.mask)
        ids = op.wires.copy()
        local_ids = ids >= 0
        ids[local_ids] = wire[ids[local_ids]]
        return Local(op.block, ids)

    def move_guards(i):
        if i in t.narrow_checks:
            guards[len(ops)] = [
                (tuple(wire[list(ids)]), width) for ids, width in t.narrow_checks[i]
            ]

    for i, (op, stage) in enumerate(zip(t.ops, t.stages, strict=True)):
        move_guards(i)
        if i in starts:
            for d in starts[i]:
                if available:
                    slot = heappop(available)
                else:
                    slot = top
                    top += 1
                wire[d] = slot
        ops.append(remap(op))
        stages.append(stage)
        for producer in retire[i]:
            load = t.ops[producer]
            # X and CNOT loads are self-adjoint even with replicated controls.
            ops.append(remap(load))
            stages.append("eager routing uncomputation")
            for slot in wire[starts[producer]]:
                heappush(available, int(slot))
    move_guards(final)
    if (wire < 0).any() or len(available) != top - len(kept):
        raise ArithmeticError("physical wire allocation incomplete")
    t.post = [remap(op) for op in t.post]
    t.capillary_acceleration = tuple(
        tuple(wire[list(x)]) for x in t.capillary_acceleration
    )
    t.viscous_acceleration = tuple(tuple(wire[list(x)]) for x in t.viscous_acceleration)
    t.limiter_flag = tuple(wire[list(t.limiter_flag)])
    t.allocation = dict(
        original_planes=size,
        final_planes=top,
        candidate_planes=int(selected.sum()),
        pool_peak=top - len(kept),
        released_loads=len(starts),
        saved_logical_wires=(size - top) * t.n,
    )
    t.ops, t.stages, t.narrow_checks, t.cursor = ops, stages, guards, top
    t.consts.clear()
    t.neighbours.clear()
    t.fitted.clear()
    t.closed_for_allocation = True
    return t
