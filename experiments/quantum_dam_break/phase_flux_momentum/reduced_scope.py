"""Small, connected gate-level dam-break check for the frozen primary physics."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from milestone38.dam_break import geometry, initial_conditions
from milestone38.integer_check import block_reference
from qlbm.multiphase import Physics, build, quantize
from qlbm.multiphase.evolution import bank_count, resources as evolution_resources
from qlbm.multiphase.evolution import schedule

from .reference import advance as classical_advance


def run(
    shape=(4, 4, 8), steps=2, k=40, storage="history", banks=None,
    field_output=None,
):
    """Run a connected population-register trajectory and compare independent paths.

    The quantum-gate simulator prepares the populations once, applies the
    timestep oracle repeatedly without reading intermediate population banks,
    and decodes only the endpoint. The integer and floating references are
    evaluated separately for verification.
    """
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    cfg = Physics.primary_validation()
    populations, background, host = initial_conditions(tuple(shape), cfg)
    ticks = quantize(populations, k)
    program = build(
        tuple(shape),
        cfg,
        k,
        background,
        share_faces=True,
        recycle_workspace=True,
        phase_momentum="donor",
        compact_arithmetic=True,
        pressure_transport="balanced",
    )

    # The independent references run outside the connected gate execution.
    integer = ticks
    floating = ticks / program.S
    for _ in range(steps):
        integer, _ = block_reference(program, integer)
        floating, _ = classical_advance(
            floating,
            cfg,
            background,
            scheme="donor",
            pressure_transport="balanced",
        )

    allocated_banks = bank_count(steps, storage, banks)
    registers = program.bits(allocated_banks - 1)
    program.initialize(registers, ticks)
    initial_registers = registers.copy()
    for source, target, inverse in schedule(steps, storage, banks=banks):
        program.apply_pair(registers, source, target, inverse)
    endpoint_bank = steps if storage == "history" else 1
    endpoint = program.read(registers, endpoint_bank)
    if not np.array_equal(endpoint, integer):
        raise AssertionError("gate endpoint differs from independent integer reference")
    if not np.array_equal(program.read(registers, 0), ticks):
        raise AssertionError("initial population bank was modified")

    alpha = endpoint[19:].sum(axis=0) / program.S
    alpha_initial = ticks[19:].sum(axis=0) / program.S
    alpha_reference = floating[19:].sum(axis=0)
    if alpha.min() < 0 or alpha.max() > 1:
        raise AssertionError("phase fraction left [0,1]")
    phase_mass_drift = int(endpoint[19:].sum(dtype=object)) - int(
        ticks[19:].sum(dtype=object)
    )
    if phase_mass_drift:
        raise AssertionError("global phase mass changed")

    error = np.abs(endpoint / program.S - floating)
    gate_macros = host.decode(endpoint[:19] / program.S, endpoint[19:] / program.S)
    reference_macros = host.decode(floating[:19], floating[19:])
    phase_difference = alpha - alpha_reference
    velocity_difference = gate_macros[5] - reference_macros[5]
    pressure_difference = gate_macros[4] - reference_macros[4]
    if field_output is not None:
        field_path = Path(field_output)
        field_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            field_path,
            initial_phase=alpha_initial.astype(np.float32),
            final_phase=alpha.astype(np.float32),
            shape_zyx=np.asarray(shape, dtype=np.int32),
            fractional_bits=np.asarray(k, dtype=np.int32),
            steps=np.asarray(steps, dtype=np.int32),
        )
    cost = evolution_resources(program, steps, storage, banks=banks)
    cost["one_step_oracle_by_stage"] = program.resources(1)["per_step_by_stage"]
    for source, target, inverse in schedule(
        steps, storage, inverse=True, banks=banks
    ):
        program.apply_pair(registers, source, target, inverse)
    if not np.array_equal(registers, initial_registers):
        raise AssertionError("inverse trajectory did not restore all registers")
    return {
        "status": "passed",
        "physics": asdict(cfg),
        "shape_zyx": list(shape),
        "cells": int(np.prod(shape)),
        "fractional_bits": k,
        "connected_gate_timesteps": steps,
        "storage_schedule": storage,
        "checkpoint_banks": allocated_banks,
        "intermediate_population_readouts": 0,
        "endpoint_integer_disagreements": 0,
        "adjoint_restored_initial_registers": True,
        "endpoint_sha256": hashlib.sha256(endpoint.tobytes()).hexdigest(),
        "field_output": str(field_output) if field_output is not None else None,
        "max_population_error_vs_float_reference": float(error.max()),
        "phase_fraction_rmse_vs_float_reference": float(
            np.sqrt(np.mean(phase_difference**2))
        ),
        "max_phase_fraction_difference_vs_float_reference": float(
            np.max(np.abs(phase_difference))
        ),
        "max_velocity_component_difference_vs_float_reference": float(
            np.max(np.abs(velocity_difference))
        ),
        "max_pressure_difference_vs_float_reference": float(
            np.max(np.abs(pressure_difference))
        ),
        "phase_fraction_range": [float(alpha.min()), float(alpha.max())],
        "phase_mass_drift_ticks": phase_mass_drift,
        "initial_geometry": geometry(ticks[19:].sum(axis=0) / program.S),
        "final_geometry": geometry(alpha),
        "resources": cost,
        "workspace_allocation": program.allocation,
        "execution": "custom packed reversible-gate simulator; no physical QPU",
    }


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--shape", type=int, nargs=3, default=(4, 4, 8), metavar=("Z", "Y", "X")
    )
    cli.add_argument("--steps", type=int, default=2)
    cli.add_argument("--bits", type=int, default=40)
    cli.add_argument(
        "--storage", choices=("history", "pebbled", "budgeted"), default="history"
    )
    cli.add_argument("--banks", type=int)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--field-output", type=Path)
    args = cli.parse_args()
    result = run(
        tuple(args.shape), steps=args.steps, k=args.bits,
        storage=args.storage, banks=args.banks, field_output=args.field_output
    )
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")
    print(encoded)
