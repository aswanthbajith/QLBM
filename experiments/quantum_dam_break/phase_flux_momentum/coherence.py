"""Conventional simulator checks of the signed shift and donor-routing gate families."""

import argparse
from pathlib import Path

import numpy as np
from milestone38.dam_break import write_status
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qulacs import QuantumState
from qulacs.gate import CNOT, TOFFOLI, X

from qlbm import CircuitCompiler
from qlbm.multiphase.gates import product, rounded_shift, split_word
from qlbm.multiphase.kernels.basis import append_gates


def check(name):
    circuits = {
        "floor_product": lambda: product(2, 1, compact=True, floor=True),
        "signed_half": lambda: rounded_shift(4, 3, 1),
        "donor_split": lambda: split_word(3),
        "signed_product": lambda: product(2, 1, True, compact=True),
    }
    c = circuits[name]()
    q = QuantumCircuit(c.nqubits)
    active = c.inputs + c.outputs
    amps = np.ones(1 << active, dtype=complex)
    address = np.arange(len(amps))
    for j in range(active):
        angle = (j + 2) * 0.17
        q.ry(angle, j)
        q.s(j)
        amps *= np.where((address >> j) & 1, 1j * np.sin(angle / 2), np.cos(angle / 2))
    q.cz(0, active - 1)
    amps *= np.where((address & 1) & ((address >> (active - 1)) & 1), -1, 1)
    initial = np.zeros(1 << c.nqubits, complex)
    initial[: len(amps)] = amps
    target = address.copy()
    if name == "signed_half":
        signed = (address % 16 + 8) % 16 - 8
        target ^= (((signed + 1) // 2) % 16) << 4
    elif name in ("signed_product", "floor_product"):
        a = ((address & 3) + 2) % 4 - 2
        b = (((address >> 2) & 3) + 2) % 4 - 2
        raw = a * b
        if name == "signed_product":
            target ^= (((raw + 1) // 2) % 4) << 4
            target ^= (raw % 2) << 6
        else:
            target ^= ((raw // 2) % 4) << 4
    else:
        values = (address >> 1) & 7
        target ^= np.where(address & 1, values << 4, values << 7)
    expected = np.zeros_like(initial)
    expected[target] = amps
    append_gates(q, c.gates)
    q.save_statevector("forward")
    append_gates(q, c.gates[::-1])
    q.save_statevector("backward")
    device = AerSimulator(method="statevector")
    compiled = CircuitCompiler("QISKIT", "QISKIT").compile(
        q, device, optimization_level=0
    )
    job = device.run(compiled, shots=1).result()
    if not job.success:
        raise ArithmeticError(job.status)
    state = QuantumState(c.nqubits)
    state.load(initial)
    errors = {}
    for label, rows, reference in (
        ("forward", c.gates, expected),
        ("backward", c.gates[::-1], initial),
    ):
        for dst, a, b in rows:
            if a < 0:
                gate = X(int(dst))
            elif b < 0:
                gate = CNOT(int(a), int(dst))
            else:
                gate = TOFFOLI(int(a), int(b), int(dst))
            gate.update_quantum_state(state)
        errors[label] = {
            "Aer_L2": float(np.linalg.norm(np.asarray(job.data()[label]) - reference)),
            "Qulacs_L2": float(np.linalg.norm(state.get_vector() - reference)),
        }
        assert max(errors[label].values()) < 5e-13
    return dict(
        name=name,
        qubits=c.nqubits,
        amplitudes_each_comparison=len(initial),
        coherent_input_output_configurations=len(amps),
        logical_kernel=c.resources(),
        errors=errors,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    out = cli.parse_args().report
    write_status(
        out,
        dict(
            status="completed",
            dense_kernels=[
                check(name) for name in ("signed_half", "donor_split", "signed_product")
            ],
        ),
    )
