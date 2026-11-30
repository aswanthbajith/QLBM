"""Four-branch sparse interference through the recycled timestep and a regional phase readout."""

import argparse
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate
from qiskit.quantum_info import Statevector

from qlbm.multiphase import PhaseRegionMass, Physics, build, quantize
from qlbm.multiphase.checkpoints import plan, readout_plan
from qlbm.multiphase.evolution import resources
from milestone38.dam_break import write_status
from milestone38.integer_check import block_reference
from milestone38.validation import fixture


def witness(
    n=8, phase_momentum="baseline", use_visiting=False, pressure_transport="original"
):
    t = build(
        (2, 2, 2),
        Physics(gravity=0),
        32,
        share_faces=True,
        recycle_workspace=True,
        phase_momentum=phase_momentum,
        pressure_transport=pressure_transport,
    )
    region = PhaseRegionMass(t.shape, t.k, np.flatnonzero(t.positions[:, 2] == 1))
    schedule = readout_plan(n) if use_visiting else plan(n)
    base = fixture("flat", t.shape)
    moving = fixture("moving", t.shape)
    cases = []
    expected = []
    for address in range(4):
        v = base.copy()
        if address & 1:
            v[:19] = moving[:19]
        if address & 2:
            v[19:] = moving[19:]
        ticks = quantize(v, t.k)
        cases.append(ticks)
        oracle = ticks.copy()
        for _ in range(n):
            oracle, _ = block_reference(t, oracle)
        expected.append(int(oracle[19:].reshape(7, -1)[:, region.sites].sum()))
    # Choose on the independent reference before running the actual circuit.
    # Coarsest fractional/digital place with a nonseparable two-path phase table.
    bit = next(
        i
        for i in reversed(range(region.width))
        if sum((w >> i) & 1 for w in expected) % 2
    )
    target = np.array([(w >> bit) & 1 for w in expected])
    patterns = []
    for ticks in cases:
        temp = t.bits(1)
        t.initialize(temp, ticks)
        patterns.append(temp[: t.bank].copy())
    delta_f = patterns[0] ^ patterns[1]
    delta_h = patterns[0] ^ patterns[2]
    np.testing.assert_array_equal(patterns[3], patterns[0] ^ delta_f ^ delta_h)
    # H on both path qubits and S on path bit zero. Four exact sparse amplitudes.
    amplitudes = np.array([1, 1j, 1, 1j], complex) / 2
    observed = []
    for address in range(4):
        r = t.bits(schedule.banks - 1)
        r[: t.bank] ^= patterns[0]
        if address & 1:
            r[: t.bank] ^= delta_f
        if address & 2:
            r[: t.bank] ^= delta_h
        for a, b, rev in schedule.moves():
            t.apply_pair(r, a, b, rev)
        tmp = np.zeros(region.extra, np.uint8)
        bank = r[t.bank : 2 * t.bank]
        region.apply(bank, tmp)
        # Exact simulation of Z on a single physical wire, no population decode.
        observed.append(int(tmp[bit]))
        if tmp[bit]:
            amplitudes[address] *= -1
        region.apply(bank, tmp, True)
        assert not tmp.any()
        for a, b, rev in schedule.moves(True):
            t.apply_pair(r, a, b, rev)
        if address & 2:
            r[: t.bank] ^= delta_h
        if address & 1:
            r[: t.bank] ^= delta_f
        r[: t.bank] ^= patterns[0]
        assert not r.any()
    np.testing.assert_array_equal(observed, target)
    amps = amplitudes * np.array([1, -1j, 1, -1j])
    had = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    readout = np.kron(had, had) @ amps
    # Conventional two-qubit interferometer for the independently predicted truth table.
    q = QuantumCircuit(2)
    q.h([0, 1])
    q.s(0)
    q.append(DiagonalGate((1 - 2 * target).tolist()), [0, 1])
    q.sdg(0)
    q.h([0, 1])
    expected_amplitudes = Statevector(q).data
    assert Statevector(readout).equiv(Statevector(expected_amplitudes))
    probabilities = abs(readout) ** 2
    np.testing.assert_allclose(probabilities, [0.25] * 4, atol=1e-14)

    def ones(z):
        return sum(int(x).bit_count() for x in z.ravel())

    return dict(
        status="completed",
        phase_momentum=phase_momentum,
        steps=n,
        shape=t.shape,
        bank_move_calls=2 * schedule.calls,
        visiting_readout=use_visiting,
        pressure_transport=pressure_transport,
        regional_volume_ticks=expected,
        selected_bit=bit,
        expected_phase_bits=target.tolist(),
        observed_phase_bits=observed,
        zero_remaining_data_on_all_branches=True,
        measured_path_probabilities=probabilities.tolist(),
        unmarked_control=[1, 0, 0, 0],
        complex_path_amplitudes_after_inverse_H=[
            [float(v.real), float(v.imag)] for v in readout
        ],
        preparation_each_way=dict(
            X=ones(patterns[0]), CNOT=ones(delta_f) + ones(delta_h)
        ),
        regional_additions_each_way=region.resources(),
        evolution_each_way=resources(t, n, "budgeted", for_observable=use_visiting),
        execution="Exact custom sparse simulation of four fluid configurations. Qiskit checks the separate two-qubit reference interferometer.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument(
        "--phase-momentum",
        choices=("baseline", "centered", "donor"),
        default="baseline",
    )
    p.add_argument("--visiting", action="store_true")
    p.add_argument(
        "--pressure-transport", choices=("original", "balanced"), default="original"
    )
    a = p.parse_args()
    write_status(a.report, dict(status="running"))
    try:
        out = witness(
            phase_momentum=a.phase_momentum,
            use_visiting=a.visiting,
            pressure_transport=a.pressure_transport,
        )
    except BaseException as e:
        write_status(a.report, dict(status="failed", error=str(e)))
        raise
    write_status(a.report, out)
