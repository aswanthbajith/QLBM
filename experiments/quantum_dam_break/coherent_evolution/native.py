"""Execute a serialized Qiskit circuit definition on scalar wires through consecutive steps."""

import argparse
from array import array
from pathlib import Path

import numpy as np
from numba import njit
from qlbm.multiphase import build, Physics, quantize, TwoPhasePopulationStep
from qlbm.multiphase.checkpoints import plan
from qlbm.multiphase.qcfd import WordKernel
from milestone38.dam_break import write_status
from milestone38.evolution import resources
from milestone38.integer_check import block_reference
from milestone38.validation import fixture


def export_template(t, path):
    circuit = TwoPhasePopulationStep(t).circuit
    ids = {q: i for i, q in enumerate(circuit.qubits)}
    kernels, inverse, key_to_id = [], [], {}
    args, offsets, kinds = array("i"), [0], []
    for instruction in circuit.data:
        op = instruction.operation
        if isinstance(op, WordKernel):
            key = (op.forward_name, op.backward)
            if key not in key_to_id:
                key_to_id[key] = len(kernels)
                kernels.append(op.block.gates)
                inverse.append(op.backward)
            kind = 3 + key_to_id[key]
        else:
            kind = {"x": 0, "cx": 1, "swap": 2}[op.name]
        args.extend(ids[q] for q in instruction.qubits)
        kinds.append(kind)
        offsets.append(len(args))
    np.savez_compressed(
        path,
        version=1,
        compact_arithmetic=t.compact_arithmetic,
        phase_momentum=getattr(t, "phase_momentum", "baseline"),
        recycle_workspace=bool(getattr(t, "closed_for_allocation", False)),
        shape=t.shape,
        k=t.k,
        wires=circuit.num_qubits,
        bank=t.bank * t.n,
        kind=np.array(kinds, np.int16),
        args=np.frombuffer(args, np.int32),
        offsets=np.array(offsets, np.int64),
        gate_offsets=np.cumsum([0] + [len(k) for k in kernels], dtype=np.int64),
        dagger=np.array(inverse, bool),
        gates=np.vstack(kernels),
    )


@njit(cache=True)
def apply(bits, physical, kind, offsets, args, gate_offsets, dagger, gates, inv):
    for count in range(len(kind)):
        i = len(kind) - 1 - count if inv else count
        code = kind[i]
        xy = offsets[i]
        if code == 0:
            bits[physical[args[xy]]] ^= 1
        elif code == 1:
            bits[physical[args[xy + 1]]] ^= bits[physical[args[xy]]]
        elif code == 2:
            a, b = physical[args[xy]], physical[args[xy + 1]]
            bits[a], bits[b] = bits[b], bits[a]
        else:
            j = code - 3
            start, stop = gate_offsets[j], gate_offsets[j + 1]
            wires = physical[args[xy : offsets[i + 1]]]
            reverse = dagger[j] != inv
            for h in range(stop - start):
                dst, a, b = gates[stop - h - 1 if reverse else start + h]
                if (a < 0 or bits[wires[a]]) and (b < 0 or bits[wires[b]]):
                    bits[wires[dst]] ^= 1


def bit_array(ticks, pw):
    bits = (ticks.reshape(26, 1, -1) >> np.arange(pw)[None, :, None]) & 1
    return bits.astype(np.uint8).ravel()


def verify(
    path,
    steps,
    recycle_workspace=False,
    phase_momentum="baseline",
    compact_arithmetic=False,
):
    t = build(
        (2, 2, 2),
        Physics(gravity=0),
        32,
        share_faces=True,
        recycle_workspace=recycle_workspace,
        phase_momentum=phase_momentum,
        compact_arithmetic=compact_arithmetic,
    )
    export_template(t, path)
    with np.load(path, allow_pickle=False) as data:
        wires, bank = int(data["wires"]), int(data["bank"])
        instructions = tuple(
            data[n]
            for n in ("kind", "offsets", "args", "gate_offsets", "dagger", "gates")
        )
    move_plan = plan(steps)
    oracle_words = quantize(fixture("moving", t.shape), t.k)
    input_bits = bit_array(oracle_words, t.pw)
    for _ in range(steps):
        oracle_words, _ = block_reference(t, oracle_words)
    bits = np.zeros(wires + (move_plan.banks - 2) * bank, np.uint8)
    bits[:bank] = input_bits
    local = np.arange(wires, dtype=np.int32)
    physical = local.copy()
    physical[2 * bank :] += (move_plan.banks - 2) * bank
    trace = []
    for reverse in (False, True):
        for a, b, rev in move_plan.moves(reverse):
            physical[:bank] = local[:bank] + a * bank
            physical[bank : 2 * bank] = local[bank : 2 * bank] + (b - 1) * bank
            apply(bits, physical, *instructions, rev)
            if not reverse:
                trace.append([a, b, int(rev)])
        np.testing.assert_array_equal(bits[:bank], input_bits)
        if reverse:
            assert not bits[bank:].any()
        else:
            np.testing.assert_array_equal(
                bits[bank : 2 * bank], bit_array(oracle_words, t.pw)
            )
            assert not bits[2 * bank :].any()
    kinds, _, _, gate_offsets, _, _ = instructions
    counts = np.bincount(kinds, minlength=3 + len(gate_offsets) - 1)
    n = int(counts[0] + counts[1] + 3 * counts[2] + counts[3:] @ np.diff(gate_offsets))
    cost = resources(t, steps, "budgeted")
    assert n * move_plan.calls == sum(cost[k] for k in ("X", "CNOT", "Toffoli"))
    return dict(
        status="completed",
        phase_momentum=phase_momentum,
        compact_arithmetic=compact_arithmetic,
        recycle_workspace=recycle_workspace,
        shape=t.shape,
        fractional_bits=t.k,
        steps=steps,
        bank_moves=trace,
        output_bits_compared=bank,
        workspace_clean=True,
        full_inverse_pass=True,
        template_native_instructions=len(kinds),
        elementary_operations_per_application=n,
        forward_and_reverse_elementary_operations=2 * n * move_plan.calls,
        resources=cost,
        execution="Scalar binary-wire walker of serialized native Qiskit instructions and their adjoints.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("template", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--steps", type=int, default=32)
    cli.add_argument("--recycle-workspace", action="store_true")
    cli.add_argument(
        "--phase-momentum",
        choices=("baseline", "centered", "donor"),
        default="baseline",
    )
    cli.add_argument("--compact-arithmetic", action="store_true")
    a = cli.parse_args()
    write_status(a.report, dict(status="running"))
    try:
        result = verify(
            a.template,
            a.steps,
            a.recycle_workspace,
            a.phase_momentum,
            a.compact_arithmetic,
        )
    except BaseException as exc:
        write_status(a.report, dict(status="failed", error=str(exc)))
        raise
    write_status(a.report, result)
