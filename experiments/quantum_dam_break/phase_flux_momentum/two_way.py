"""Follow two independent interventions through the complete connected quantum circuit."""

import argparse
from pathlib import Path

import numpy as np
from milestone38.dam_break import write_status
from milestone38.integer_check import block_reference

from qlbm.multiphase import Physics, build, quantize

from .interventions import distributions
from .reference import advance


def orbit(circuit, integer, cfg, ticks, horizons):
    """Check every output against the integer and dense fluid paths, then reverse the orbit."""
    steps = max(horizons)
    wire = circuit.bits(steps)
    circuit.initialize(wire, ticks)
    before = wire.copy()
    expected = ticks.copy()
    fluid = ticks / circuit.S
    mass = ticks[19:].sum(dtype=object)
    rows = {}
    max_error = 0.0
    for n in range(1, steps + 1):
        circuit.advance(wire, n - 1)
        expected, _ = block_reference(integer, expected)
        fluid, _ = advance(fluid, cfg, scheme="donor")
        actual = circuit.read(wire, n)
        np.testing.assert_array_equal(actual, expected)
        alpha = actual[19:].sum(axis=0)
        if (
            alpha.min() < 0
            or alpha.max() > circuit.S
            or alpha.sum(dtype=object) != mass
        ):
            raise ArithmeticError("phase bound or mass failure")
        error = float(np.max(abs(actual / circuit.S - fluid)))
        if not np.isfinite(error) or error >= 1e-9:
            raise ArithmeticError(
                f"independent floating reference differed at step {n}"
            )
        max_error = max(max_error, error)
        if n in horizons:
            rows[n] = actual, fluid.copy()
    if wire[(steps + 1) * circuit.bank :].any():
        raise AssertionError("temporary workspace occupied at endpoint")
    for i in reversed(range(steps)):
        circuit.advance(wire, i, inverse=True)
    np.testing.assert_array_equal(wire, before)
    return rows, max_error


def experiment(cfg, horizons=(1, 2, 4, 8, 16, 32)):
    """Measure phase-current and velocity interventions under identical material settings."""
    shape = (4, 4, 4)
    circuit = build(
        shape,
        cfg,
        48,
        share_faces=True,
        recycle_workspace=True,
        phase_momentum="donor",
        compact_arithmetic=True,
    )
    integer = build(shape, cfg, 48, phase_momentum="donor")
    z = np.indices(shape)[0]
    alpha = 0.5 + 0.3 * np.tanh((z - 1.5) / 1.5)
    vx = 0.01 * (z - 1.5) / 2
    base = quantize(distributions(alpha, vx), 48)
    h_changed = base.copy()
    h_changed[24, 2, 1, 1] += circuit.S // 256
    h_changed[19, 2, 1, 1] -= circuit.S // 256
    f_changed = base.copy()
    f_changed[1, 2, 1, 1] += circuit.S // 512
    f_changed[2, 2, 1, 1] -= circuit.S // 512
    np.testing.assert_array_equal(h_changed[19:].sum(axis=0), base[19:].sum(axis=0))
    np.testing.assert_array_equal(f_changed[:19].sum(axis=0), base[:19].sum(axis=0))
    cases = [
        orbit(circuit, integer, cfg, ticks, horizons)
        for ticks in (base, h_changed, f_changed)
    ]
    rows = []
    for n in horizons:
        entry = {"step": n}
        base_gate, base_ref = cases[0][0][n]
        for name, variant, subset in (
            ("phase_current_to_f", 1, slice(0, 19)),
            ("velocity_to_h", 2, slice(19, None)),
        ):
            gate, ref = cases[variant][0][n]
            signal = (gate[subset] - base_gate[subset]) / circuit.S
            error = float(np.max(abs(signal - (ref[subset] - base_ref[subset]))))
            if error >= 2e-9:
                raise AssertionError("independent intervention response differed")
            entry[name] = dict(
                changed_words=int(np.count_nonzero(signal)),
                max_abs_response=float(abs(signal).max()),
                max_response_reference_error=error,
            )
        if (
            bool(entry["phase_current_to_f"]["changed_words"]) != (cfg.ratio != 1)
            or not entry["velocity_to_h"]["changed_words"]
        ):
            raise AssertionError("intervention controls failed")
        rows.append(entry)
    res = circuit.resources(max(horizons))
    return dict(
        density_ratio=cfg.ratio,
        viscosity_ratio=cfg.mu_ratio,
        observations=rows,
        compared_integer_words=3 * max(horizons) * 26 * int(np.prod(shape)),
        maximum_float_population_error=max(c[1] for c in cases),
        inverses_and_clean_workspace=3,
        logical_qubits=res["logical_qubits"],
        forward_gates=res["total"],
    )


def study():
    """Compare water–air and uniform-material controls with the same initial shear."""
    return dict(
        status="passed",
        shape_zyx=[4, 4, 4],
        fractional_bits=48,
        input_changes="At (z,y,x)=(2,1,1), move 1/256 from h0 to h(+z) or 1/512 from f(-x) to f(+x). Each has a separate unperturbed comparison. Both retain local zeroth moments.",
        setup="Closed walls, diffuse interface, shear, zero gravity and zero surface tension.",
        unequal_material=experiment(Physics(gravity=0, sigma=0)),
        equal_material_control=experiment(
            Physics(gravity=0, sigma=0, ratio=1, mu_ratio=1)
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    target = cli.parse_args().output
    write_status(target, {"status": "running"})
    try:
        record = study()
    except BaseException as exc:
        write_status(target, {"status": "failed", "reason": repr(exc)})
        raise
    write_status(target, record)
