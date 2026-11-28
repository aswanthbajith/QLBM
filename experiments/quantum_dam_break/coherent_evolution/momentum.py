"""A controlled test for density transport and physical streamwise momentum."""

import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np
from qlbm.multiphase import Physics, build, quantize
from milestone27.solver import ThreeDDamBreak
from milestone38.dam_break import write_status
from milestone38.reference import C, V, W, step
from milestone38.integer_check import block_reference


def case(ratio, shear):
    cfg = Physics(gravity=0, sigma=0, ratio=ratio)
    shape = (8, 8, 8)
    z, _, _ = np.indices(shape)
    alpha = 0.5 + 0.3 * np.tanh((z - 3.5) / 1.5)
    u = 0.01 * ((z - 3.5) / 4) if shear else np.full(shape, 0.01)
    cu = C[:, 0, None, None, None] * u
    f = W[:, None, None, None] * (3 * cu + 4.5 * cu**2 - 1.5 * u**2)
    h = V[:, None, None, None] * alpha * (1 + 4 * cu[:7])
    tape = build(shape, cfg, 48, share_faces=True, recycle_workspace=True)
    host = ThreeDDamBreak(shape=shape, **asdict(cfg))
    initial = []
    final = []
    classical = []
    flags = []
    for bump in (-1 / 256, 1 / 256):
        changed = h.copy()
        changed[5, 3, 3, 3] += bump
        changed[0, 3, 3, 3] -= bump
        ticks = quantize(np.concatenate((f, changed)), tape.k)
        initial.append(ticks)
        regs = tape.bits(1)
        tape.initialize(regs, ticks)
        tape.advance(regs, 0)
        gate = tape.read(regs, 1)
        final.append(gate)
        assert not regs[2 * tape.bank :].any()
        exact, flag = block_reference(tape, ticks)
        flags.append(flag)
        np.testing.assert_array_equal(gate, exact)
        ref, _ = step(ticks / tape.S, cfg)
        classical.append(ref)
    np.testing.assert_array_equal(initial[0][:19], initial[1][:19])
    np.testing.assert_array_equal(
        initial[0][19:].sum(axis=0), initial[1][19:].sum(axis=0)
    )
    np.testing.assert_array_equal(final[0][:19], final[1][:19])
    delta = final[1][19:].sum(axis=0) - final[0][19:].sum(axis=0)
    assert delta.sum(dtype=object) == 0 and np.any(delta)
    j = np.einsum("i,i...->...", C[:, 0], final[0][:19])
    cross = sum(int(a) * int(b) for a, b in zip(delta.flat, j.flat))
    raw = (1 - 1 / ratio) * cross / tape.S**2

    def measured(v):
        a, rho, _, _, _, u, _, _ = host.decode(v[:19], v[19:])
        rawj = np.einsum("i,i...->...", C[:, 0], v[:19])
        return np.array([np.sum(rho * rawj), np.sum(rho * u[0])])

    measured_difference = measured(final[1] / tape.S) - measured(final[0] / tape.S)
    ref_difference = measured(classical[1]) - measured(classical[0])
    np.testing.assert_allclose(measured_difference[0], raw, atol=2e-14, rtol=0)
    np.testing.assert_allclose(measured_difference, ref_difference, atol=1e-12, rtol=0)
    return dict(
        ratio=ratio,
        initial_shear=shear,
        initial_alpha_and_f_identical=True,
        identical_final_f=True,
        limiter_flags=flags,
        changed_phase_cells=int(np.count_nonzero(delta)),
        phase_sum_difference_ticks=int(delta.sum(dtype=object)),
        peak_phase_difference=float(abs(delta).max() / tape.S),
        integer_cross_term=str(cross),
        raw_momentum_difference_exact_scaled=float(raw),
        corrected_momentum_difference=float(measured_difference[1]),
        classical_momentum_differences=ref_difference.tolist(),
        maximum_population_error=float(
            max(abs(v / tape.S - r).max() for v, r in zip(final, classical))
        ),
    )


def study():
    primary = case(998 / 1.2, True)
    uniform = case(998 / 1.2, False)
    equal = case(1, True)
    assert abs(primary["raw_momentum_difference_exact_scaled"]) > 1e-8
    assert abs(uniform["raw_momentum_difference_exact_scaled"]) < 1e-12
    assert equal["raw_momentum_difference_exact_scaled"] == 0
    return dict(
        status="completed",
        phase_kinetic_perturbation=1 / 256,
        changed_directions=["rest", "+z"],
        primary=primary,
        uniform_velocity_control=uniform,
        equal_density_control=equal,
        interpretation="The current first hydro collision cannot respond to a change only in the nonconserved phase flux. The counterexample concerns these kinetic initial conditions.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    write_status(args.report, dict(status="running"))
    try:
        value = study()
    except BaseException as exc:
        write_status(args.report, dict(status="failed", error=str(exc)))
        raise
    write_status(args.report, value)
