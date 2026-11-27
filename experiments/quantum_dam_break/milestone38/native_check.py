"""Verify a QCFD/Qiskit export by an independent scalar-wire circuit walk."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
from .dam_break import write_status
from .integer_check import block_reference
from .evolution import resources
from .qcfd import TwoPhasePopulationStep, WordKernel
from .solver import quantize
from .step import build
from .validation import fixture


@njit(cache=True)
def apply_block(bits, gate_array, ids, backward):
    for i in range(len(gate_array)):
        t, a, b = gate_array[len(gate_array) - 1 - i if backward else i]
        if (a < 0 or bits[ids[a]]) and (b < 0 or bits[ids[b]]):
            bits[ids[t]] ^= 1


def verify(steps=1, storage="history"):
    start = perf_counter()
    t = build((2, 2, 2), k=32)
    qc = TwoPhasePopulationStep(t, steps, storage=storage).circuit
    compiled = perf_counter() - start
    ticks = quantize(fixture("moving", t.shape), t.k)
    history = [ticks]
    for _ in range(steps):
        expected, _ = block_reference(t, history[-1])
        history.append(expected)
    if storage == "pebbled":
        history = [ticks, history[-1]]
    bits = np.zeros(qc.num_qubits, np.uint8)
    source_bits = (
        (ticks.reshape(26, 1, t.n) >> np.arange(t.pw)[None, :, None]) & 1
    ).ravel()
    bits[: t.n * t.bank] = source_bits
    indices = {q: i for i, q in enumerate(qc.qubits)}
    elementary = 0
    start = perf_counter()
    for instruction in qc.data:
        gate = instruction.operation
        ids = np.fromiter(
            (indices[q] for q in instruction.qubits),
            np.int32,
            count=len(instruction.qubits),
        )
        if isinstance(gate, WordKernel):
            apply_block(bits, gate.block.gates, ids, gate.backward)
            elementary += len(gate.block.gates)
        elif gate.name == "x":
            bits[ids[0]] ^= 1
            elementary += 1
        elif gate.name == "cx":
            bits[ids[1]] ^= bits[ids[0]]
            elementary += 1
        elif gate.name == "swap":
            bits[ids] = bits[ids[::-1]]
            elementary += 3
        else:
            raise ValueError(gate.name)
    elapsed = perf_counter() - start
    for index, expected in enumerate(history):
        desired = (
            (expected.reshape(26, 1, t.n) >> np.arange(t.pw)[None, :, None]) & 1
        ).ravel()
        begin = index * t.n * t.bank
        np.testing.assert_array_equal(bits[begin : begin + t.n * t.bank], desired)
    if np.any(bits[len(history) * t.n * t.bank :]):
        raise AssertionError("nonzero native workspace or temporary bank")
    cost = resources(t, steps, storage)
    count = sum(cost[gate] for gate in ("X", "CNOT", "Toffoli"))
    if elementary != count or qc.num_qubits != cost["logical_qubits"]:
        raise AssertionError("framework export and accounting differ")
    return dict(
        shape_zyx=t.shape,
        fractional_bits=t.k,
        steps=steps,
        storage=storage,
        native_qubits=qc.num_qubits,
        native_instructions=qc.size(),
        expanded_X_CNOT_Toffoli=elementary,
        result_bits_compared=len(desired),
        input_result_and_clean_scratch_pass=True,
        compile_seconds=compiled,
        scalar_walk_seconds=elapsed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--storage", choices=["history", "pebbled"], default="history")
    args = parser.parse_args()
    result = verify(args.steps, args.storage)
    write_status(args.report, result)
    print(json.dumps(result, indent=2))
