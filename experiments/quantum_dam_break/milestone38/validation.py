"""Population, causal, inverse and exact-integer acceptance for the small lattice."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from milestone27.solver import ThreeDDamBreak
from .dam_break import write_status
from .integer_check import block_reference
from .reference import C, W, V, step as float_step
from .solver import quantize
from .step import Physics, build

SHAPE = (4, 4, 4)


def fixture(name, shape=SHAPE):
    z, y, x = np.indices(shape)
    radius = np.sqrt((x - 1.6) ** 2 + (y - 1.3) ** 2 + (z - 1.8) ** 2)
    curved = 0.5 - 0.42 * np.tanh(radius - 1.5)
    fields = {
        "air": 0.0,
        "water": 1.0,
        "flat": 0.5,
        "curved": curved,
        "moving": curved,
        "limiter": 1 / 1024,
        "gas_shear": 0.0,
        "liquid_shear": 1.0,
        "random": curved,
    }
    alpha = np.broadcast_to(fields[name], shape)
    h = V[:, None, None, None] * alpha
    f = np.zeros((19, *shape))
    if name == "moving":
        f += (3 * W * C[:, 0])[:, None, None, None] * 0.012
    if name in ("gas_shear", "liquid_shear"):
        f[1:3] += 0.002
        f[3:5] -= 0.002
    if name == "limiter":
        h[1, 1, 1, 1] += 0.02
        h[0, 1, 1, 1] -= 0.02
    if name == "random":
        rng = np.random.default_rng(38)
        f += rng.normal(0, 0.0008, f.shape)
        delta = rng.uniform(-0.005, 0.005, (6, *shape))
        h[1:] += delta
        h[0] -= delta.sum(axis=0)
    return np.concatenate((f, h))


def verify_case(program, cfg, name, steps, exact_steps):
    raw = quantize(fixture(name, program.shape), program.k)
    banks = program.bits(steps)
    program.initialize(banks, raw)
    ref = raw / program.S
    old = ThreeDDamBreak(shape=program.shape, **asdict(cfg))
    legacy_f, legacy_h = ref[:19].copy(), ref[19:].copy()
    original = raw.copy()
    stage_errors = np.zeros(3)
    limited_steps, checked_words = 0, 0
    fct_decisions = []
    for i in range(steps):
        exact = None
        if i < exact_steps:
            exact, decision = block_reference(program, raw)
            fct_decisions.append(decision)
        program.advance(banks, i)
        raw = program.read(banks, i + 1)
        ref, hits = float_step(ref, cfg)
        limited_steps += hits > 0
        legacy_f, legacy_h = old.step(legacy_f, legacy_h, "reference")
        out = raw / program.S
        stage_errors = np.maximum(
            stage_errors,
            [
                abs(out[:19] - ref[:19]).max(),
                abs(out[19:] - ref[19:]).max(),
                abs(ref - np.concatenate((legacy_f, legacy_h))).max(),
            ],
        )
        if exact is not None:
            np.testing.assert_array_equal(raw, exact)
            checked_words += raw.size
        if stage_errors[:2].max() > 1e-8 or stage_errors[2] > 1e-11:
            raise AssertionError((name, i + 1, stage_errors))
        if int(raw[19:].sum()) != int(original[19:].sum()):
            raise AssertionError("phase mass changed in integer ticks")
        a = out[19:].sum(axis=0)
        if a.min() < -1e-11 or a.max() > 1 + 1e-11:
            raise AssertionError("phase bounds")
    np.testing.assert_array_equal(program.read(banks, 0), original)
    if np.any(banks[(steps + 1) * program.bank :]):
        raise AssertionError("workspace dirty")
    for i in reversed(range(steps)):
        program.advance(banks, i, inverse=True)
    np.testing.assert_array_equal(program.read(banks, 0), original)
    if np.any(banks[program.bank :]):
        raise AssertionError("inverse left a nonzero wire")
    if name == "limiter" and (not limited_steps or True not in fct_decisions):
        raise AssertionError(
            "manufactured case failed to exercise active flux correction"
        )
    return dict(
        case=name,
        steps=steps,
        max_f_error=float(stage_errors[0]),
        max_h_error=float(stage_errors[1]),
        max_independent_vs_legacy_error=float(stage_errors[2]),
        exact_output_words=checked_words,
        integer_disagreements=0,
        limited_reference_steps=limited_steps,
        circuit_limiter_flags_on_verified_steps=fct_decisions,
        phase_drift_ticks=0,
        inverse_restored_all_banks=True,
        clean_workspace=True,
    )


def first(program, name):
    z = program.bits(1)
    program.initialize(z, quantize(fixture(name), program.k))
    program.advance(z, 0)
    return program.read(z, 1) / program.S


def acceptance():
    start = perf_counter()
    cfg = Physics(gravity=0.0)
    program = build(SHAPE, cfg)
    cases = []
    for name, steps in [
        ("air", 2),
        ("water", 2),
        ("flat", 2),
        ("curved", 5),
        ("moving", 5),
        ("random", 8),
        ("limiter", 3),
        ("gas_shear", 2),
        ("liquid_shear", 2),
    ]:
        cases.append(verify_case(program, cfg, name, steps, min(steps, 2)))
    flat, curved, moving = [
        first(program, name) for name in ("flat", "curved", "moving")
    ]
    no_surface = build(SHAPE, replace(cfg, sigma=0))
    same_material = build(SHAPE, replace(cfg, ratio=1, mu_ratio=1))
    curved_no_surface = first(no_surface, "curved")
    shear_results = [first(program, n) for n in ("gas_shear", "liquid_shear")]
    control_shear = [first(same_material, n) for n in ("gas_shear", "liquid_shear")]
    effects = dict(
        curvature_to_f=float(abs(curved[:19] - flat[:19]).max()),
        curvature_to_f_with_sigma_zero=float(
            abs(curved_no_surface[:19] - flat[:19]).max()
        ),
        velocity_to_h=float(abs(moving[19:] - curved[19:]).max()),
        material_to_shear_f=float(
            abs(shear_results[0][:19] - shear_results[1][:19]).max()
        ),
        material_to_shear_f_with_equal_properties=float(
            abs(control_shear[0][:19] - control_shear[1][:19]).max()
        ),
    )
    if not (
        effects["curvature_to_f"] > 1e-8
        and effects["curvature_to_f_with_sigma_zero"] == 0
        and effects["velocity_to_h"] > 1e-4
        and effects["material_to_shear_f"] > 1e-5
        and effects["material_to_shear_f_with_equal_properties"] == 0
    ):
        raise AssertionError(("coupling intervention", effects))

    precision = []
    # Same moving input is quantized independently at each precision.
    for k in (32, 40, 48):
        t = program if k == 48 else build(SHAPE, cfg, k)
        r = verify_case(t, cfg, "moving", 1, 1)
        precision.append(
            dict(bits=k, max_f_error=r["max_f_error"], max_h_error=r["max_h_error"])
        )

    return dict(
        numerical_pass=True,
        shape_zyx=SHAPE,
        config=asdict(cfg),
        cases=cases,
        max_abs_causal_changes=effects,
        precision=precision,
        resources_for_four_steps=program.resources(4),
        duration_seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    args = cli.parse_args()
    args.report.parent.mkdir(exist_ok=True, parents=True)
    # Invalidate an earlier result before work starts.
    write_status(args.report, {"status": "running"})
    try:
        result = acceptance()
    except BaseException as exc:
        write_status(
            args.report, dict(status="failed", error=f"{type(exc).__name__}: {exc}")
        )
        raise
    write_status(args.report, dict(result, status="completed"))
    print(json.dumps(result["max_abs_causal_changes"], indent=2))
