"""Long-horizon small-lattice memory-budget experiment with a separate arithmetic and fluid oracle."""

import argparse
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import json
import os
from contextlib import nullcontext
from itertools import islice
from tempfile import NamedTemporaryFile
from milestone38.checkpoint import durable_replace, exclusive_run
import numpy as np
from qlbm.multiphase import build, Physics, quantize
from qlbm.multiphase.checkpoints import plan
from qlbm.multiphase.evolution import resources
from milestone38.reference import step
from milestone38.integer_check import block_reference
from milestone38.validation import fixture
from milestone38.dam_break import write_status
from .verify import checksum


def payload_digest(key, arrays):
    """Bind the step, layout signature, observations and raw register checkpoint."""
    digest = sha256(key.encode())
    for name in sorted(arrays):
        value = np.asarray(arrays[name])
        digest.update(json.dumps([name, value.dtype.str, value.shape]).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def checked_payload(state, key):
    values = {
        name: state[name]
        for name in state.files
        if name not in ("signature", "payload_sha256")
    }
    if "payload_sha256" in state.files and str(
        state["payload_sha256"]
    ) != payload_digest(key, values):
        raise ValueError("checkpoint payload integrity failed")
    return values


def save_state(file, key, **arrays):
    with NamedTemporaryFile(dir=file.parent, delete=False) as tmp:
        try:
            np.savez(
                tmp, signature=key, payload_sha256=payload_digest(key, arrays), **arrays
            )
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
    durable_replace(Path(tmp.name), file)


def run(
    n, bank_limit, resume_dir=None, recycle_workspace=False, phase_momentum="baseline"
):
    cfg = Physics(gravity=0)
    t = build(
        (2, 2, 2),
        cfg,
        48,
        share_faces=True,
        recycle_workspace=recycle_workspace,
        phase_momentum=phase_momentum,
    )
    initial = quantize(fixture("moving", t.shape), t.k)
    ref = initial / t.S
    original = build(t.shape, cfg, t.k, phase_momentum=phase_momentum)
    reference_step = step
    if phase_momentum != "baseline":
        from functools import partial
        from phase_flux_momentum.reference import advance

        reference_step = partial(advance, scheme=phase_momentum)
    exact = initial.copy()
    max_error = np.zeros(2)
    phase_min, phase_max = 1.0, 0.0
    mass = initial[19:].sum(dtype=object)
    p = plan(n, bank_limit)
    input_key = sha256(
        initial.tobytes()
        + json.dumps(
            [
                n,
                bank_limit,
                "48bit-shared-face-v1" + ("-recycled-v1" if recycle_workspace else ""),
                *([phase_momentum] if phase_momentum != "baseline" else []),
                list(p.moves()),
            ]
        ).encode()
    ).hexdigest()
    reference_file = resume_dir / "reference.npz" if resume_dir is not None else None
    saved = resume_dir / "registers.npz" if resume_dir is not None else None
    have_reference = False
    if reference_file is not None and reference_file.exists():
        with np.load(reference_file, allow_pickle=False) as state:
            if str(state["signature"]) != input_key:
                raise ValueError("different reference run")
            if "payload_sha256" in state.files:
                data = checked_payload(state, input_key)
                exact, ref, max_error, phase_min, phase_max = (
                    data[x]
                    for x in ("exact", "ref", "max_error", "phase_min", "phase_max")
                )
                have_reference = True
    if not have_reference:
        for i in range(n):
            exact, _ = block_reference(original, exact)
            ref, _ = reference_step(ref, cfg)
            diff = abs(exact / t.S - ref)
            max_error = np.maximum(max_error, (diff[:19].max(), diff[19:].max()))
            alpha = exact[19:].sum(axis=0)
            assert (
                alpha.sum(dtype=object) == mass
                and alpha.min() >= 0
                and alpha.max() <= t.S
            )
            phase_min = min(phase_min, alpha.min() / t.S)
            phase_max = max(phase_max, alpha.max() / t.S)
            if (i + 1) % 128 == 0:
                print("reference", i + 1, flush=True)
        if reference_file is not None:
            save_state(
                reference_file,
                input_key,
                exact=exact,
                ref=ref,
                max_error=max_error,
                phase_min=phase_min,
                phase_max=phase_max,
            )
    final_error = float(np.max(abs(exact / t.S - ref)))
    if (
        not np.isfinite(max_error).all()
        or not np.isfinite(final_error)
        or np.max(max_error) >= 1e-8
        or final_error >= 1e-8
    ):
        raise ArithmeticError("independent floating population tolerance failed")
    if not 0 <= float(phase_min) <= float(phase_max) <= 1:
        raise ArithmeticError("independent phase bounds failed")
    z = t.bits(p.banks - 1)
    t.initialize(z, initial)
    input_bits = z[: t.bank].copy()
    start_move = 0
    seconds = 0.0
    result = None
    endpoint_source = "observed gate bank"
    recovery_calls = 0

    def observe(registers):
        words = t.read(registers, 1)
        np.testing.assert_array_equal(words, exact)
        np.testing.assert_array_equal(registers[: t.bank], input_bits)
        if registers[2 * t.bank :].any():
            raise AssertionError("temporary wires remained after forward circuit")
        return words

    if saved is not None and saved.exists():
        with np.load(saved, allow_pickle=False) as state:
            if str(state["signature"]) != input_key:
                raise ValueError("different checkpoint plan or input")
            data = checked_payload(state, input_key)
            z[:] = data["registers"]
            if checksum(z) != str(state["digest"]):
                raise ValueError("register checkpoint integrity failed")
            start_move = int(state["moves"])
            if not 0 <= start_move <= 2 * p.calls:
                raise ValueError("invalid move index")
            seconds = float(state["forward_seconds"])
            if start_move >= p.calls:
                if "endpoint" in data:
                    result = data["endpoint"]
                    np.testing.assert_array_equal(result, exact)
                    endpoint_source = "persisted gate observation"
                else:
                    # Older runs saved only the live registers. Undo their executed
                    # adjoint prefix on a copy to recover the actual forward bank.
                    at_end = z.copy()
                    recovery_calls = start_move - p.calls
                    done = list(islice(p.moves(True), recovery_calls))
                    for a, b, inv in reversed(done):
                        t.apply_pair(at_end, a, b, not inv)
                    result = observe(at_end)
                    endpoint_source = "recovered from legacy gate registers"
    for rev in (False, True):
        offset = p.calls if rev else 0
        skip = max(0, start_move - offset)
        if skip >= p.calls:
            continue
        start = perf_counter()
        for index, (a, b, inv) in enumerate(islice(p.moves(rev), skip, None), skip + 1):
            t.apply_pair(z, a, b, inv)
            if index == p.calls and not rev:
                result = observe(z)
            if saved is not None and (index % 128 == 0 or index == p.calls):
                elapsed = seconds + (perf_counter() - start if not rev else 0)
                save_state(
                    saved,
                    input_key,
                    registers=z,
                    digest=checksum(z),
                    moves=offset + index,
                    forward_seconds=elapsed,
                    **({"endpoint": result} if result is not None else {}),
                )
            if index % 512 == 0:
                print("adjoint" if rev else "forward", index, flush=True)
        if not rev:
            seconds += perf_counter() - start
    np.testing.assert_array_equal(z[: t.bank], input_bits)
    if z[t.bank :].any():
        raise AssertionError("adjoint failed to clear registers")
    if result is None:
        raise AssertionError("missing observed forward endpoint")
    return dict(
        status="completed",
        endpoint_source=endpoint_source,
        legacy_recovery_oracle_calls=recovery_calls,
        phase_momentum=phase_momentum,
        recycle_workspace=recycle_workspace,
        steps=n,
        shape=t.shape,
        fractional_bits=t.k,
        max_float_error_through_horizon=dict(
            f=float(max_error[0]), h=float(max_error[1])
        ),
        float_comparison_within_1e_minus_8=bool(max_error.max() < 1e-8),
        final_float_max_error=float(np.max(abs(result / t.S - ref))),
        phase_mass_drift_ticks=0,
        phase_min=float(phase_min),
        phase_max=float(phase_max),
        endpoint_integer_disagreements=0,
        endpoint_sha256=checksum(result),
        bit_count=result.size * t.pw,
        clean_temporaries=True,
        adjoint_restored_all_bits=True,
        forward_simulator_seconds=seconds,
        reference_words=int(exact.size * n),
        resources=resources(t, n, "budgeted", banks=bank_limit),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=1280)
    p.add_argument("--banks", type=int, default=64)
    p.add_argument(
        "--resume-dir", type=Path, help="durable simulator register checkpoints"
    )
    p.add_argument("--recycle-workspace", action="store_true")
    p.add_argument(
        "--phase-momentum",
        choices=("baseline", "centered", "donor"),
        default="baseline",
    )
    a = p.parse_args()
    if a.resume_dir is not None:
        a.resume_dir.mkdir(exist_ok=True, parents=True)
    lock = exclusive_run(a.resume_dir) if a.resume_dir is not None else nullcontext()
    with lock:
        write_status(a.output, dict(status="running"))
        try:
            d = run(
                a.steps, a.banks, a.resume_dir, a.recycle_workspace, a.phase_momentum
            )
        except BaseException as e:
            write_status(a.output, dict(status="failed", error=str(e)))
            raise
        write_status(a.output, d)
