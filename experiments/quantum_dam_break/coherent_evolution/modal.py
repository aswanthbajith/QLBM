"""Held-out test of spatially enriched, bidirectional quadratic Carleman coordinates."""

import argparse
from itertools import combinations_with_replacement, product
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import StatePreparation, UnitaryGate
from qiskit.quantum_info import Operator, Statevector
from qulacs import QuantumState
from qulacs.gate import DenseMatrix

from qlbm.multiphase import Physics, build, quantize
from milestone38.reference import C, W, V, step
from milestone38.validation import fixture
from milestone38.dam_break import write_status
from .reduced import block


def trajectory(amplitude, gate_check=False):
    shape = (4, 4, 4)
    cfg = Physics(gravity=0)
    fields = fixture("curved", shape)
    z, _, x = np.indices(shape)
    fields[:19] += (
        (3 * W * C[:, 0])[:, None, None, None]
        * 0.01
        * np.cos(np.pi * (z + 0.5) / 4)
        * amplitude[0]
    )
    fields[19:] += (
        V[:, None, None, None] * 0.02 * np.cos(np.pi * (x + 0.5) / 4) * amplitude[1]
    )
    ticks = quantize(fields, 48)
    v = ticks / (1 << 48)
    hist = [v]
    if gate_check:
        t = build(shape, cfg, 48, share_faces=True)
        regs = t.bits(64)
        t.initialize(regs, ticks)
    maxerr = 0.0
    for n in range(64):
        v, _ = step(v, cfg)
        hist.append(v)
        if gate_check:
            t.advance(regs, n)
            maxerr = max(maxerr, float(abs(t.read(regs, n + 1) / t.S - v).max()))
    if gate_check:
        assert not regs[65 * t.bank :].any() and maxerr < 1e-8
    return np.stack(hist).reshape(65, -1), maxerr


def features(z, pairs):
    return np.concatenate(([1.0], z, [z[i] * z[j] for i, j in pairs]))


def lift(rows, pairs):
    """Truncate each product of the affine-plus-quadratic first-moment rows at degree two."""
    d = len(rows)
    k = 1 + d
    M = np.zeros((k + len(pairs), k + len(pairs)))
    M[0, 0] = 1
    M[1:k] = rows
    for s, (i, j) in enumerate(pairs, k):
        a, b = rows[i], rows[j]
        v = a[0] * b + b[0] * a
        v[0] = a[0] * b[0]
        for m, (u, w) in enumerate(pairs, k):
            v[m] += a[1 + u] * b[1 + w]
            if u != w:
                v[m] += a[1 + w] * b[1 + u]
        M[s] = v
    return M


def simulate_block(matrix, initial, output):
    U, scale = block(matrix)
    q = (len(U) // 2).bit_length() - 1
    v = np.zeros(1 << q)
    v[: len(initial)] = initial / np.linalg.norm(initial)
    unit = QuantumCircuit(q + 1)
    unit.append(UnitaryGate(U), range(q + 1))
    native = transpile(
        unit, basis_gates=["cx", "u3"], optimization_level=1, seed_transpiler=39
    )
    qasm2.dump(native, str(output))
    actual = qasm2.load(str(output))
    # QASM2 has no global phase. Measure the full operator discrepancy after
    # round-tripping the serialized gate, then propagate its induced-norm bound.
    emitted = Operator(actual).data
    alignment = np.vdot(U, emitted)
    alignment /= abs(alignment)
    synthesis_error = float(np.linalg.norm(emitted - alignment * U, ord=2))
    if synthesis_error > 1e-8:
        raise AssertionError(
            ("unitary synthesis exceeds population study tolerance", synthesis_error)
        )
    prepare = StatePreparation(v)
    p = QuantumCircuit(q)
    p.append(prepare, range(q))
    cost = transpile(
        p, basis_gates=["cx", "u3"], optimization_level=1, seed_transpiler=39
    )
    check = []
    for n in (1, 2, 4):
        circuit = QuantumCircuit(q + n)
        circuit.append(prepare, range(q))
        st = QuantumState(q + n)
        data = np.zeros(1 << (q + n), complex)
        data[: len(v)] = v
        st.load(data)
        for i in range(n):
            wires = [*range(q), q + i]
            circuit.compose(actual, wires, inplace=True)
            DenseMatrix(wires, U).update_quantum_state(st)
        expected = np.zeros(len(v))
        expected[: len(initial)] = (
            np.linalg.matrix_power(matrix / scale, n) @ v[: len(initial)]
        )
        qiskit = Statevector(circuit).data[: len(v)]
        phase = np.vdot(expected, qiskit)
        phase /= abs(phase)
        error = float(np.linalg.norm(qiskit - phase * expected))
        tolerance = n * synthesis_error + 20 * np.finfo(float).eps * (
            1 + cost.size() + n * actual.size()
        )
        if error > tolerance:
            raise AssertionError(("compiled state norm error", error, tolerance))
        expected_probability = np.linalg.norm(expected) ** 2
        np.testing.assert_allclose(
            np.linalg.norm(qiskit) ** 2, expected_probability, rtol=2e-7, atol=0
        )
        np.testing.assert_allclose(st.get_vector()[: len(v)], expected, atol=1e-13)
        check.append(
            dict(
                steps=n,
                log10_probability=float(np.log10(expected_probability)),
                compiled_state_L2_error=error,
                native_gate_roundoff_budget=tolerance,
                probability_relative_error=float(
                    abs(np.linalg.norm(qiskit) ** 2 / expected_probability - 1)
                ),
            )
        )
    return dict(
        data_wires=q,
        flag_wires_per_step=1,
        scale=float(scale),
        compiled_block_operator_norm_error=synthesis_error,
        gates_one_block=dict(actual.count_ops()),
        gates_prep=dict(cost.count_ops()),
        statevectors=check,
    )


def run(root):
    train = list(product((-0.6, 0.0, 0.6), repeat=2))
    hold = [(0.11, -0.17), (-0.27, 0.19), (0.38, 0.31)]
    records = np.stack([trajectory(a)[0] for a in train])
    flat = records.reshape(-1, records.shape[-1])
    test = [trajectory(a, i == 0) for i, a in enumerate(hold)]
    split = 19 * 64
    centre = flat.mean(axis=0)
    svd = []
    for sector in (slice(None, split), slice(split, None)):
        _, s, vh = np.linalg.svd(flat[:, sector] - centre[sector], full_matrices=False)
        svd.append((s, vh))
    cases = []
    for r in (2, 3):
        vectors = np.zeros((2 * r, flat.shape[-1]))
        vectors[:r, :split] = svd[0][1][:r]
        vectors[r:, split:] = svd[1][1][:r]
        scaling = np.max(np.abs((flat - centre) @ vectors.T), axis=0)

        def project_fields(v):
            return ((v - centre) @ vectors.T) / scaling

        def reconstruct(z):
            return centre + (z * scaling) @ vectors

        fields = project_fields(records)
        d = 2 * r
        pairs = list(combinations_with_replacement(range(d), 2))
        X = np.stack([features(c, pairs) for c in fields[:, :-1].reshape(-1, d)])
        Y = fields[:, 1:].reshape(-1, d)
        coeff, _, rank, _ = np.linalg.lstsq(X, Y, rcond=1e-9)
        M = lift(coeff.T, pairs)
        output = []
        for amplitude, (truth, _) in zip(hold, test):
            z = project_fields(truth[0])
            v = features(z, pairs)
            initial = np.linalg.norm(v)
            opscale = np.linalg.norm(M, 2) * (1 + 1e-12)
            floor = []
            history = []
            direct = z.copy()
            for n in range(1, 65):
                v = M @ v
                stable = np.isfinite(direct).all() and np.max(abs(direct)) < 1e40
                if stable:
                    direct = coeff.T @ features(direct, pairs)
                nearest = reconstruct(project_fields(truth[n]))
                floor.append(float(np.linalg.norm(nearest - truth[n])))
                if n in (1, 8, 32, 64):
                    pred = reconstruct(v[1 : 1 + d])
                    diff = abs(pred - truth[n])
                    h = pred[split:].reshape(7, -1).sum(axis=0)
                    history.append(
                        dict(
                            steps=n,
                            max_f_error=float(diff[:split].max()),
                            max_h_error=float(diff[split:].max()),
                            projected_population_error=float(
                                abs(nearest - truth[n]).max()
                            ),
                            mass_drift=float(h.sum() - truth[0, split:].sum()),
                            phase_min=float(h.min()),
                            phase_max=float(h.max()),
                            direct_polynomial_error=float(
                                abs(reconstruct(direct) - truth[n]).max()
                            )
                            if stable
                            else None,
                            log10_joint_success=float(
                                2
                                * (
                                    np.log10(np.linalg.norm(v) / initial)
                                    - n * np.log10(opscale)
                                )
                            ),
                        )
                    )
            output.append(
                dict(
                    initial=amplitude,
                    history=history,
                    max_L2_projection_loss=max(floor),
                )
            )
        encoding = simulate_block(
            M,
            features(project_fields(test[0][0][0]), pairs),
            root / f"modal_{r}_{r}.qasm",
        )
        cases.append(
            dict(
                modes_per_family=r,
                features=len(M),
                fit_rank=int(rank),
                training_condition_number=float(np.linalg.cond(X)),
                truncation_model="autonomous fitted first moments with degree-two lifted products",
                calibration_feature_residual=float(abs(X @ coeff - Y).max()),
                test=output,
                quantum_encoding=encoding,
                population_tolerance_1e_minus_8_pass=all(
                    max(x["max_f_error"], x["max_h_error"]) <= 1e-8
                    for t in output
                    for x in t["history"]
                ),
            )
        )
    return dict(
        status="completed",
        training_inputs=train,
        training_transitions=len(train) * 64,
        held_out_inputs=hold,
        independent_gate_error_first_held_out=test[0][1],
        fit_cutoff=1e-9,
        cases=cases,
        production_replaced=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    a = cli.parse_args()
    write_status(a.report, dict(status="running"))
    try:
        result = run(a.report.parent)
    except BaseException as exc:
        write_status(a.report, dict(status="failed", error=str(exc)))
        raise
    write_status(a.report, result)
