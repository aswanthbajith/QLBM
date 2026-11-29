"""Reversible timestep schedules, independent of lattice fields."""

from functools import lru_cache
from qlbm.multiphase.checkpoints import plan, readout_plan


def bank_count(steps, storage, banks=None, *, for_observable=False):
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("positive integer timestep count required")
    if storage == "budgeted":
        make_plan = readout_plan if for_observable else plan
        return make_plan(steps, banks).banks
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


def schedule(
    steps, storage="history", inverse=False, *, banks=None, for_observable=False
):
    """Yield input bank, target bank and direction for each actual timestep call."""
    count = bank_count(steps, storage, banks, for_observable=for_observable)
    if storage == "budgeted":
        make_plan = readout_plan if for_observable else plan
        yield from make_plan(steps, banks).moves(inverse)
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


def resources(program, steps, storage="history", *, banks=None, for_observable=False):
    banks = bank_count(steps, storage, banks, for_observable=for_observable)
    make_plan = readout_plan if for_observable else plan
    base = program.resources(1)
    evaluations = (
        steps
        if storage == "history"
        else (make_plan(steps, banks).calls if storage == "budgeted" else calls(steps))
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


def readout_resources(program, steps, observable, *, banks=None):
    """Count the forward visit, observable addition and inverse on the actual logical layout."""
    if tuple(program.shape) != observable.shape or program.pw != observable.pw:
        raise ValueError("observable and population wire layouts differ")
    schedule = readout_plan(steps, banks)
    step = program.resources(1)
    out = observable.resources()
    calls = 2 * schedule.calls
    return dict(
        steps=steps,
        banks=schedule.banks,
        forward_calls=schedule.calls,
        timestep_oracle_applications=calls,
        measured_bits=out["measured_bits"],
        logical_qubits=schedule.banks * step["one_bank_qubits"]
        + step["work_qubits"]
        + out["additional_wires"],
        population_qubits=schedule.banks * step["one_bank_qubits"],
        temporary_qubits=step["work_qubits"] + out["clean_ancillas"],
        gates={
            key: calls * step["per_step"][key] + out.get(key, 0)
            for key in ("X", "CNOT", "Toffoli", "depth_bound")
        },
        observable=out,
        preparation_included=False,
    )
