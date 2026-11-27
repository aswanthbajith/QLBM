"""Reversible timestep schedules, independent of lattice fields."""

from functools import lru_cache


def bank_count(steps, storage):
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("positive integer timestep count required")
    if storage == "history":
        return steps + 1
    if storage == "pebbled":
        return 2 + (steps - 1).bit_length()
    raise ValueError("storage must be history or pebbled")


@lru_cache(maxsize=128)
def calls(steps):
    if steps == 1:
        return 1
    left = steps // 2
    return 2 * calls(left) + calls(steps - left)


def schedule(steps, storage="history", inverse=False):
    """Yield input bank, target bank and direction for each actual timestep call."""
    count = bank_count(steps, storage)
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


def resources(program, steps, storage="history"):
    banks = bank_count(steps, storage)
    base = program.resources(1)
    evaluations = steps if storage == "history" else calls(steps)
    return dict(
        storage=storage,
        simulated_timesteps=steps,
        one_step_applications=evaluations,
        banks=banks,
        logical_qubits=banks * base["one_bank_qubits"] + base["work_qubits"],
        final_readout_bits=base["full_output_bits"],
        **{k: v * evaluations for k, v in base["per_step"].items()},
    )
