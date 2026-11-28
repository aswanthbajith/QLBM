"""Reversible timestep schedules, independent of lattice fields."""

from functools import lru_cache
from qlbm.multiphase.checkpoints import plan


def bank_count(steps, storage, banks=None):
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("positive integer timestep count required")
    if storage == "budgeted":
        return plan(steps, banks).banks
    if banks is not None:
        raise ValueError("explicit bank budget requires budgeted storage")
    if storage == "history":
        return steps + 1
    if storage == "pebbled":
        return 2 + (steps - 1).bit_length()
    raise ValueError("storage must be history, pebbled or budgeted")


@lru_cache(maxsize=128)
def calls(steps):
    if steps == 1:
        return 1
    left = steps // 2
    return 2 * calls(left) + calls(steps - left)


def schedule(steps, storage="history", inverse=False, *, banks=None):
    """Yield input bank, target bank and direction for each actual timestep call."""
    count = bank_count(steps, storage, banks)
    if storage == "budgeted":
        yield from plan(steps, banks).moves(inverse)
        return
    if storage == "history":
        for i in reversed(range(steps)) if inverse else range(steps):
            yield i, i + 1, inverse
        return

    def bridge(n, source, target, free, backward):
        if n == 1:
            yield source, target, backward
            return
        left = n // 2
        middle, *remaining = free
        yield from bridge(left, source, middle, remaining, False)
        yield from bridge(n - left, middle, target, remaining, backward)
        yield from bridge(left, source, middle, remaining, True)

    yield from bridge(steps, 0, 1, range(2, count), inverse)


def resources(program, steps, storage="history", *, banks=None):
    banks = bank_count(steps, storage, banks)
    base = program.resources(1)
    evaluations = (
        steps
        if storage == "history"
        else (plan(steps, banks).calls if storage == "budgeted" else calls(steps))
    )
    return dict(
        storage=storage,
        simulated_timesteps=steps,
        one_step_applications=evaluations,
        banks=banks,
        logical_qubits=banks * base["one_bank_qubits"] + base["work_qubits"],
        final_readout_bits=base["full_output_bits"],
        **{k: v * evaluations for k, v in base["per_step"].items()},
    )
