"""Sparse-state interference witness for two connected nonlinear population updates."""

import argparse
from pathlib import Path
import numpy as np

from .dam_break import write_status
from .evolution import bank_count, schedule, resources
from .integer_check import block_reference
from .solver import quantize
from .step import build, Physics
from .validation import fixture


def verify(*, steps=2, storage="pebbled", share_faces=False, recycle_workspace=False):
    t = build(
        (2, 2, 2),
        Physics(gravity=0),
        32,
        share_faces=share_faces,
        recycle_workspace=recycle_workspace,
    )
    # H then S prepares the path qubit in (|0> + i|1>)/sqrt(2).
    path = np.array([1, 1j]) / np.sqrt(2)
    path_initial = path.copy()
    probe = []
    expected = []
    prep = 0
    for branch, name in enumerate(("air", "moving")):
        z = t.bits(bank_count(steps, storage) - 1)
        ticks = quantize(fixture(name, t.shape), t.k)
        # The first branch is vacuum. Ones in the second template each give
        # one actual path-controlled X on the corresponding input wire.
        template = np.zeros_like(z[: t.bank])
        state = t.bits(1)
        t.initialize(state, ticks)
        template[:] = state[: t.bank]
        if not branch and template.any():
            raise AssertionError("first branch must begin in the zero register")
        if branch:
            z[: t.bank] ^= template
            prep = sum(int(m).bit_count() for m in template.ravel())
        classical = ticks
        for _ in range(steps):
            classical, _ = block_reference(t, classical)
        expected.append((int(classical[19, 1, 1, 1]) >> (t.k - 3)) & 1)
        for a, b, reverse in schedule(steps, storage):
            t.apply_pair(z, a, b, reverse)
        # A physical Z on the 1/8 bit of h0 at cell (1,1,1).
        wire = t.bank + 19 * t.pw + (t.k - 3)
        bit = (int(z[wire, 0]) >> 7) & 1
        probe.append(bit)
        if bit:
            path[branch] *= -1
        for a, b, reverse in schedule(steps, storage, True):
            t.apply_pair(z, a, b, reverse)
        if branch:
            z[: t.bank] ^= template
        if z.any():
            raise AssertionError("path remains entangled with a data wire")
    if probe != expected or probe != [0, 1]:
        raise AssertionError("phase probe disagrees with exact population bits")
    # Only after both branches recover identical zero data can amplitudes
    # interfere. Apply inverse S and H on the two-dimensional path register.
    inverse_s = np.diag([1, -1j])
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)

    def probabilities(amplitudes):
        return np.abs(hadamard @ inverse_s @ amplitudes) ** 2

    with_z, control = probabilities(path), probabilities(path_initial)
    np.testing.assert_allclose(with_z, [0, 1], atol=1e-14)
    np.testing.assert_allclose(control, [1, 0], atol=1e-14)
    cost = resources(t, steps, storage)
    return dict(
        numerical_pass=True,
        storage=storage,
        share_faces=share_faces,
        recycle_workspace=recycle_workspace,
        shape_zyx=t.shape,
        fractional_bits=t.k,
        steps=steps,
        method="exact two-branch sparse simulation; reversible gates permute labels, Z changes phase",
        probe="h0 at z=1,y=1,x=1, bit k-3",
        probe_bits=probe,
        path_probabilities_with_Z=with_z.tolist(),
        path_probabilities_without_Z=control.tolist(),
        logical_qubits=cost["logical_qubits"] + 1,
        preparation_CNOT_each_way=prep,
        readout_bits=1,
        full_input_evolution_applications=2 * cost["one_step_applications"],
        witness_gate_counts=dict(
            X=2 * cost["X"],
            CNOT=2 * (cost["CNOT"] + prep),
            Toffoli=2 * cost["Toffoli"],
            H=2,
            S=1,
            S_dagger=1,
            Z=1,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    write_status(args.report, verify())
