"""Two-mode degree-two Carleman closure probe for the same closed D3Q19/D3Q7 map.

Calibration, projection and validation are deliberately separate from the exact solver.
This is a scoped approximation experiment with quantum block-encoding tests.
"""

import argparse
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import StatePreparation, UnitaryGate
from qiskit.quantum_info import Statevector
from qulacs import QuantumState
from qulacs.gate import DenseMatrix

from milestone38.dam_break import write_status
from milestone38.reference import C, W, V, step, derivatives
from milestone38.step import Physics
from milestone38.validation import fixture

EXPONENTS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
TIMES = (1, 2, 4, 8, 16, 32, 64)


def features(z):
    x, y = z
    return np.array([1, x, y, x * x, x * y, y * y])


def product_row(a, b):
    row = np.zeros(6)
    for c, (i, j) in zip(a, EXPONENTS):
        for d, (k, l) in zip(b, EXPONENTS):
            degree = (i + k, j + l)
            if degree in EXPONENTS:
                row[EXPONENTS.index(degree)] += c * d
    return row


def model(kind):
    cfg = Physics(gravity=0)
    base = fixture(kind, (4, 4, 4))
    z, y, x = np.indices(base.shape[1:])
    modes = np.zeros((2, *base.shape))
    modes[0, :19] = (
        (3 * W * C[:, 0])[:, None, None, None] * 0.01 * np.cos(np.pi * (z + 0.5) / 4)
    )
    modes[1, 19:] = V[:, None, None, None] * 0.02 * np.cos(np.pi * (x + 0.5) / 4)
    vectors = modes.reshape(2, -1)

    def reconstruct(c):
        return base + np.tensordot(c, modes, axes=1)

    def project(f):
        return (vectors @ (f - base).ravel()) / np.sum(vectors * vectors, axis=1)

    def response(x, y):
        return project(step(reconstruct([x, y]), cfg)[0])

    h = 0.25
    zero = response(0, 0)
    xp, xm, yp, ym = [response(*p) for p in [(h, 0), (-h, 0), (0, h), (0, -h)]]
    mixed = (response(h, h) - response(h, -h) - response(-h, h) + response(-h, -h)) / (
        4 * h * h
    )
    a, b = np.column_stack(
        (
            zero,
            (xp - xm) / (2 * h),
            (yp - ym) / (2 * h),
            (xp + xm - 2 * zero) / (2 * h * h),
            mixed,
            (yp + ym - 2 * zero) / (2 * h * h),
        )
    )
    M = np.vstack(
        (
            [1, 0, 0, 0, 0, 0],
            a,
            b,
            product_row(a, a),
            product_row(a, b),
            product_row(b, b),
        )
    )
    held = []
    for c in (
        [0.11, -0.17],
        [-0.19, 0.13],
        [0.20, 0.05],
        [-0.04, -0.07],
        [0.35, -0.45],
    ):
        truth = step(reconstruct(c), cfg)[0]
        pred = (M @ features(c))[1:3]
        proj = project(truth)
        held.append(
            dict(
                input=c,
                projected_coordinate_error=float(np.max(abs(pred - proj))),
                removed_population_max_error=float(
                    np.max(abs(truth - reconstruct(proj)))
                ),
            )
        )
    return M, reconstruct, project, cfg, held


def block(matrix):
    size = 1 << (len(matrix) - 1).bit_length()
    padded = np.zeros((size, size))
    scale = max(1, np.linalg.norm(matrix, ord=2)) * (1 + 1e-12)
    padded[: len(matrix), : len(matrix)] = matrix / scale
    u, s, vh = np.linalg.svd(padded)
    residual = np.sqrt(np.maximum(0.0, 1 - s * s))
    unitary = np.block(
        [[padded, (u * residual) @ u.T], [(vh.T * residual) @ vh, -padded.T]]
    )
    np.testing.assert_allclose(unitary.T @ unitary, np.eye(2 * size), atol=6e-14)
    return unitary, scale


def quantum_test(matrix, z, target):
    U, scale = block(matrix)
    v = np.r_[features(z), 0.0, 0.0]
    v /= np.linalg.norm(v)
    prep = StatePreparation(v)
    op = UnitaryGate(U, label="lift")
    single = QuantumCircuit(4)
    single.append(op, range(4))
    basis = ["cx", "u3"]
    native = transpile(
        single, basis_gates=basis, optimization_level=1, seed_transpiler=39
    )
    qasm2.dump(native, str(target))
    native = qasm2.load(str(target))
    prep_qc = QuantumCircuit(3)
    prep_qc.append(prep, range(3))
    prep_cost = transpile(
        prep_qc, basis_gates=basis, optimization_level=1, seed_transpiler=39
    )
    rows = []
    for t in (1, 2, 4, 8):
        q = QuantumCircuit(3 + t)
        q.append(prep, range(3))
        for i in range(t):
            q.compose(native, qubits=[0, 1, 2, 3 + i], inplace=True)
        sv = Statevector(q).data[:8]
        # QASM2 drops the arbitrary global phase of a transpiled circuit.
        # The good-subspace probability and relative amplitudes are invariant.
        expected = np.linalg.matrix_power(matrix / scale, t) @ v[:6]
        pp = np.linalg.norm(expected) ** 2
        phase = np.vdot(expected, sv[:6])
        if abs(phase) > 0:
            phase /= abs(phase)
        np.testing.assert_allclose(sv[:6], expected * phase, atol=3e-12)
        # Independent conventional statevector backend, acting on the same unitary.
        state = QuantumState(3 + t)
        init = np.zeros(2 ** (3 + t), complex)
        init[:8] = v
        state.load(init)
        for i in range(t):
            DenseMatrix([0, 1, 2, 3 + i], U).update_quantum_state(state)
        np.testing.assert_allclose(state.get_vector()[:6], expected, atol=3e-12)
        rows.append(
            dict(
                steps=t,
                wires=3 + t,
                good_probability=float(pp),
                qiskit_good_probability=float(np.linalg.norm(sv) ** 2),
                qulacs_good_probability=float(
                    np.linalg.norm(state.get_vector()[:8]) ** 2
                ),
            )
        )
    return dict(
        block_scale=float(scale),
        data_qubits=3,
        clean_flags_per_step=1,
        gates_one_block=dict(native.count_ops()),
        depth_one_block=native.depth(),
        preparation_gates=dict(prep_cost.count_ops()),
        preparation_depth=prep_cost.depth(),
        qasm_file=target.name,
        simulated=rows,
    )


def investigate(root):
    data = {}
    z = np.array([0.11, -0.17])
    for kind in ("curved", "flat"):
        matrix, decode, project, cfg, held = model(kind)
        qt = quantum_test(matrix, z, root / f"carleman_{kind}.qasm")
        truth = decode(z)
        coord = z.copy()
        m = features(z)
        initial_norm = np.linalg.norm(m)
        rows = []
        for n in range(1, max(TIMES) + 1):
            truth, _ = step(truth, cfg)
            coord = project(step(decode(coord), cfg)[0])
            m = matrix @ m
            if n in TIMES:
                pred = decode(m[1:3])
                proj = project(truth)
                rows.append(
                    dict(
                        steps=n,
                        max_f_error=float(np.max(abs(pred[:19] - truth[:19]))),
                        max_h_error=float(np.max(abs(pred[19:] - truth[19:]))),
                        exact_projection_floor_L2=float(
                            np.linalg.norm(decode(proj) - truth)
                        ),
                        lift_population_L2_error=float(np.linalg.norm(pred - truth)),
                        repeated_projection_coordinate_error=float(
                            np.linalg.norm(coord - proj)
                        ),
                        sector_truncation_error=float(
                            np.linalg.norm(m[3:] - features(m[1:3])[3:])
                        ),
                        log10_joint_success=float(
                            2
                            * (
                                np.log10(np.linalg.norm(m) / initial_norm)
                                - n * np.log10(qt["block_scale"])
                            )
                        ),
                    )
                )
        data[kind] = dict(
            matrix=matrix.tolist(), one_step_held_out=held, trajectory=rows, encoding=qt
        )
    # Isolate the singular normal in the hydrodynamically stationary uniform mixture.
    cfg = Physics(gravity=0)
    base = fixture("flat", (4, 4, 4))
    unperturbed = step(base, cfg)[0]
    x = np.indices(base.shape[1:])[-1]
    amplitude = []
    for a in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
        initial = base.copy()
        initial[19:] += a * V[:, None, None, None] * np.cos(np.pi * (x + 0.5) / 4)
        u = step(initial, cfg)[0]
        grad = derivatives(initial[19:].sum(axis=0))[0]
        amplitude.append(
            dict(
                phase_amplitude=a,
                max_gradient=float(np.linalg.norm(grad, axis=0).max()),
                max_phase_population_response=float(
                    abs(u[19:] - unperturbed[19:]).max()
                ),
            )
        )
    return dict(
        status="completed",
        cases=data,
        uniform_normal_sensitivity=amplitude,
        fit_spacing=0.25,
        held_out_initial=z.tolist(),
        production_operator_replaced=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    a = cli.parse_args()
    write_status(a.report, dict(status="running"))
    try:
        data = investigate(a.report.parent)
    except BaseException as exc:
        write_status(a.report, dict(status="failed", error=str(exc)))
        raise
    write_status(a.report, data)
