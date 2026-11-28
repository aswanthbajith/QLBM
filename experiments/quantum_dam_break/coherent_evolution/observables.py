"""Validate a compact endpoint measurement, including coherent erasure of both fluid fields."""

import argparse
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qulacs import QuantumState
from qulacs.gate import H, S, X, CNOT, TOFFOLI
from qlbm import CircuitCompiler
from qlbm.multiphase import build, quantize, Physics
from qlbm.multiphase.checkpoints import plan
from qlbm.multiphase.observable import PhaseRegionMass, accumulator
from qlbm.multiphase.kernels.basis import append_gates
from milestone38.dam_break import write_status
from milestone38.integer_check import block_reference
from milestone38.validation import fixture


def coherent_adder():
    kernel = accumulator(3, 4)
    q = QuantumCircuit(kernel.nqubits)
    q.h(0)
    q.s(0)
    q.x(2)
    append_gates(q, kernel.gates)
    compiled = CircuitCompiler("QISKIT", "QISKIT").compile(
        q, AerSimulator(), optimization_level=1
    )
    want = np.zeros(1 << kernel.nqubits, complex)
    for source, coeff in ((4, 1), (5, 1j)):
        want[source | (((source - 8) % 16) << 3)] = coeff / np.sqrt(2)
    assert Statevector(compiled).equiv(Statevector(want))
    compiled.save_statevector()
    simulation = (
        AerSimulator(method="statevector").run(compiled).result().get_statevector()
    )
    assert Statevector(simulation).equiv(Statevector(want))
    state = QuantumState(kernel.nqubits)
    for g in (H(0), S(0), X(2)):
        g.update_quantum_state(state)
    for t, a, b in kernel.gates:
        gate = (
            X(int(t))
            if a < 0
            else (CNOT(int(a), int(t)) if b < 0 else TOFFOLI(int(a), int(b), int(t)))
        )
        gate.update_quantum_state(state)
    np.testing.assert_allclose(state.get_vector(), want, atol=2e-14)
    return dict(
        qubits=kernel.nqubits,
        elementary=len(kernel.gates),
        compiled_qcfd_counts={
            str(k): int(v)
            for k, v in compiled.count_ops().items()
            if k != "save_statevector"
        },
        qiskit_aer_pass=True,
        qulacs_pass=True,
    )


def verify():
    t = build((2, 2, 2), Physics(gravity=0), 32, share_faces=True)
    scheme = plan(32)
    sites = np.flatnonzero(t.positions[:, 2] == 1)
    obs = PhaseRegionMass(t.shape, t.k, sites)
    tape = []
    for branch, name in enumerate(("air", "moving")):
        ticks = quantize(fixture(name, t.shape), t.k)
        exact = ticks.copy()
        for _ in range(32):
            exact, _ = block_reference(t, exact)
        wanted = sum(int(x) for x in exact[19:].reshape(7, -1)[:, sites].ravel())
        r = t.bits(scheme.banks - 1)
        t.initialize(r, ticks)
        initial = r[: t.bank].copy()
        for a, b, inv in scheme.moves():
            t.apply_pair(r, a, b, inv)
        dst = r[t.bank : 2 * t.bank]
        out = np.zeros(obs.extra, np.uint8)
        obs.apply(dst, out)
        if out[obs.width :].any():
            raise AssertionError("uncleared observable workspace")
        # The silicon model applies the inverse before observing/decoding a single bit.
        for a, b, inv in scheme.moves(True):
            t.apply_pair(r, a, b, inv)
        np.testing.assert_array_equal(r[: t.bank], initial)
        assert not r[t.bank :].any()
        got = sum(int(bit) << j for j, bit in enumerate(out[: obs.width]))
        assert got == wanted
        tape.append(dict(input=name, expected=wanted, result_ticks=got))
    return dict(
        status="completed",
        steps=32,
        shape=t.shape,
        known_inputs=tape,
        final_population_and_work_banks_zero=True,
        readout=obs.resources(),
        full_population_readout_bits=t.bank * t.n,
        time_oracle_calls=2 * scheme.calls,
        standard_simulators=coherent_adder(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    write_status(args.report, dict(status="running"))
    try:
        data = verify()
    except BaseException as exc:
        write_status(args.report, dict(status="failed", error=str(exc)))
        raise
    write_status(args.report, data)
