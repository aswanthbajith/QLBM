"""QCFD-Lab QuantumComponent export of the connected population timestep.

Local kernels have lazy elementary definitions. The large default experiment
uses the bit-packed evaluator; this exporter preserves Qiskit wire identities
and the upstream component interface for circuit inspection and composition.
"""

from functools import lru_cache
from hashlib import sha256

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qlbm.components.base import QuantumComponent
from milestone16.phase_field import append_gates
from .network import Local, Route
from .evolution import bank_count, schedule
from .transport import layers


class WordKernel(Gate):
    def __init__(self, block, backward, name):
        self.block = block
        self.backward = backward
        self.forward_name = name
        super().__init__(name + ("_dg" if backward else ""), block.nqubits, [])

    def _define(self):
        circuit = QuantumCircuit(self.num_qubits, name=self.name)
        seq = self.block.gates
        append_gates(circuit, seq[::-1] if self.backward else seq)
        self.definition = circuit

    def inverse(self, annotated=False):
        return WordKernel(self.block, not self.backward, self.forward_name)


@lru_cache(maxsize=512)
def _kernel(block, backward):
    name = "word_" + sha256(block.gates.tobytes()).hexdigest()[:16]
    return WordKernel(block, backward, name)


class TwoPhasePopulationStep(QuantumComponent):
    """Native hierarchical circuit on population banks plus shared workspace."""

    def __init__(self, program, steps=1, *, storage="history"):
        super().__init__()
        self.banks = bank_count(steps, storage)
        self.storage = storage
        self.program, self.steps = program, steps
        self.circuit = self.create_circuit()

    def __str__(self):
        return f"TwoPhasePopulationStep(shape={self.program.shape}, steps={self.steps})"

    def create_circuit(self):
        t = self.program
        planes = t.cursor + t.scratch + (self.banks - 2) * t.bank
        circuit = QuantumCircuit(planes * t.n, name="two_phase_qlbm")
        for source, target, inverse in schedule(self.steps, self.storage):
            layout = t.pair_layout(self.banks, source, target).astype(np.int64)

            def append(op, backward=False):
                if isinstance(op, Local):
                    starts = layout[op.wires] * t.n
                    gate = _kernel(op.block, backward)
                    for cell in range(t.n):
                        circuit.append(gate, (starts + cell).tolist(), copy=False)
                elif isinstance(op, Route):
                    order = range(t.n) if op.order is None else op.order
                    for a, b in zip(
                        layout[op.src] * t.n, layout[op.dst] * t.n, strict=True
                    ):
                        for dst, src in enumerate(order):
                            if src >= 0:
                                circuit.cx(int(a + src), int(b + dst))
                else:
                    for dest, masks in zip(layout[op.dst] * t.n, op.mask, strict=True):
                        for group, mask in enumerate(masks):
                            word = int(mask)
                            while word:
                                bit = word & -word
                                circuit.x(int(dest) + 64 * group + bit.bit_length() - 1)
                                word ^= bit

            def stream(backward):
                base = target * t.bank * t.n
                swaps = layers(t.shape)
                for pairs in reversed(swaps) if backward else swaps:
                    for a, b in pairs:
                        da, ca = divmod(int(a), t.n)
                        db, cb = divmod(int(b), t.n)
                        for bit in range(t.pw):
                            circuit.swap(
                                base + (da * t.pw + bit) * t.n + ca,
                                base + (db * t.pw + bit) * t.n + cb,
                            )

            if inverse:
                stream(True)
            for op in t.ops:
                append(op)
            for op in t.post:
                append(op)
            for op in reversed(t.ops):
                append(op, True)
            if not inverse:
                stream(False)
        return circuit
