"""Register-width and measured logical-cost comparison for hardware QLBM cases."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import collision_increment as c
import experiment as e
import qpu_increment
import qpu_transport as qt
import streaming_optimization as so
import walls_increment as w


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "increment_results" / "resource_accounting"
LARGER_SIZES = (4, 8, 16, 32)


def _d1_probabilities(cells: int, system_qubits: int) -> np.ndarray:
    profile = np.tile(qt.PROFILE, (math.ceil(cells / 4), 1, 1))[:cells]
    populations = np.zeros_like(profile)
    for phase in (0, 1):
        populations[:, :, phase] = profile[:, :, phase] / profile[:, :, phase].sum()
    probabilities = np.zeros(1 << system_qubits, dtype=np.float64)
    for x, velocity, phase in np.ndindex(populations.shape):
        address = (x << 3) | (velocity << 1) | phase
        probabilities[address] = populations[x, velocity, phase] / 2.0
    return probabilities


def _d2_probabilities(cells_per_axis: int, system_qubits: int) -> np.ndarray:
    if cells_per_axis == 4:
        populations = e.initial2()
        flat = e.flatten(populations)
        return e.encode(flat, balanced=True)

    position_bits = int(math.log2(cells_per_axis))
    probabilities = np.zeros(1 << system_qubits, dtype=np.float64)
    velocity_weights = np.outer([2 / 3, 1 / 6, 1 / 6], [2 / 3, 1 / 6, 1 / 6])
    cell_mass = 1.0 / (cells_per_axis * cells_per_axis)
    for y in range(cells_per_axis):
        for x in range(cells_per_axis):
            for vy, vx in np.ndindex((3, 3)):
                for phase in (0, 1):
                    address = (
                        (y << (5 + position_bits))
                        | (x << 5)
                        | (vy << 3)
                        | (vx << 1)
                        | phase
                    )
                    probabilities[address] = velocity_weights[vy, vx] * cell_mass / 2.0
    return probabilities


def _resource_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for cells in LARGER_SIZES:
        position_bits = int(math.log2(cells))
        for model in ("D1Q3", "D2Q9"):
            if model == "D1Q3":
                dimensions, velocities = 1, 3
                system_qubits = position_bits + 3
                probabilities = _d1_probabilities(cells, system_qubits)
                profile = "mixed positive D1Q3 profile, repeated across cells; phase-balanced"
                if cells == 4:
                    status = "Numerically validated"
                    end_to_end = "five-qubit transport suite; no collision"
                else:
                    status = "Not implemented"
                    end_to_end = "register and generic state-preparation estimates only"
            else:
                dimensions, velocities = 2, 9
                system_qubits = 2 * position_bits + 5
                probabilities = _d2_probabilities(cells, system_qubits)
                profile = "4x4 reduced dam proxy initial state" if cells == 4 else "uniform full-support D2Q9 profile"
                if cells == 4:
                    status = "Numerically validated"
                    end_to_end = "4x4 reduced proxy; not validated water/air hydrodynamics"
                else:
                    status = "Not implemented"
                    end_to_end = "register and generic state-preparation estimates only"

            population_count = cells**dimensions * velocities * 2
            prepared = e.prep(probabilities)
            prep_metrics = so.logical_metrics(prepared, system_qubits, 0)
            rows.append(
                {
                    "model": model,
                    "grid": f"{cells}" if dimensions == 1 else f"{cells}x{cells}",
                    "cells": cells**dimensions,
                    "valid_population_values": population_count,
                    "compact_system_qubits": system_qubits,
                    "two_bit_per_population_baseline_bits": 2 * population_count,
                    "phase_balanced_state_preparation_profile": profile,
                    "logical_state_preparation_gates": len(prepared),
                    "logical_state_preparation_asap_depth": prep_metrics["logical_depth_asap"],
                    "state_preparation_max_controls": prep_metrics["max_controls"],
                    "measurement_outcomes_including_invalid_codes": 1 << system_qubits,
                    "end_to_end_status": status,
                    "implemented_scope": end_to_end,
                    "native_gates_or_routing": None,
                    "qualification": (
                        "For 4-cell D1Q3 and 4x4 D2Q9, gate counts are tied to the documented local profiles. "
                        "For larger grids, state-preparation gate-list lengths are theoretical estimates; "
                        "streaming, collision, boundaries, and target-aware compilation are not implemented."
                    ),
                }
            )
    return rows


def _implemented_step_records() -> list[dict[str, object]]:
    """Record component-wise costs only for locally implemented one-step circuits."""
    d1 = next(spec for spec in qpu_increment.specs() if spec["name"] == "nonuniform_collision_stream")
    d1_stream = d1["logical_gates"] - d1["prep_gates"] - d1["collision_gates"]

    initial = e.initial2()
    target = e.collide2(initial)
    source_flat = e.flatten(initial)
    target_flat = e.flatten(target)
    prep = e.prep(e.encode(source_flat, balanced=True))
    collision = c.dilation(source_flat, target_flat, 9, (1, 2, 3, 4), c.groups2())
    streaming = w.bounce_gates(ancilla_offset=13)
    return [
        {
            "name": "D1Q3 four-cell nonuniform collision plus one periodic stream",
            "status": "Numerically validated",
            "system_qubits": 5,
            "collision_environment_qubits": 2,
            "streaming_work_qubits": 0,
            "total_qubits": 7,
            "measurement_bits_if_all_registers_read": 7,
            "state_preparation_gates": d1["prep_gates"],
            "collision_channel_gates": d1["collision_gates"],
            "streaming_and_boundary_gates": d1_stream,
            "max_controls": d1["max_controls"],
            "classical_dependencies": ["classically computed BGK target and dilation angles", "known phase mass scales"],
            "native_synthesis": None,
        },
        {
            "name": "D2Q9 4x4 reduced proxy first collision and full-link stream",
            "status": "Numerically validated",
            "system_qubits": 9,
            "collision_environment_qubits": 4,
            "streaming_work_qubits": 4,
            "total_qubits": 17,
            "measurement_bits_if_all_registers_read": 17,
            "state_preparation_gates": len(prep),
            "collision_channel_gates": len(collision),
            "streaming_and_boundary_gates": len(streaming),
            "max_controls": max(len(gate[1]) for gate in prep + collision + streaming),
            "classical_dependencies": [
                "classical collision/recoloring/force target and preparation angles",
                "exact reconstruction and re-preparation between time steps",
                "known phase mass scales",
            ],
            "native_synthesis": None,
            "physical_model_status": "Not implemented",
        },
    ]


def build_report() -> dict[str, object]:
    rows = _resource_rows()
    steps = _implemented_step_records()
    return {
        "scope": "register-width comparison plus component costs for implemented local examples",
        "status": "Locally verified",
        "baseline_definition": (
            "The requested 48-bit baseline is modeled as two fixed-point bits per population value: "
            "4-cell D1Q3 has 4*3*2=24 values and therefore 48 bits. This is a register-width reference only, "
            "not equivalent precision for arbitrary floating populations and not a circuit-cost comparison."
        ),
        "compact_encoding": {
            "D1Q3_qubits": "ceil(log2(cells)) position + 2 direction + 1 phase",
            "D2Q9_qubits": "2*ceil(log2(cells_per_axis)) position + 4 direction + 1 phase",
            "ancillas": "reported separately; compact system qubits do not include collision or streaming work registers",
        },
        "cases": rows,
        "implemented_one_step_component_costs": steps,
        "accounting_limits": {
            "state_preparation": "logical multi-controlled-Ry count for a named profile; native decomposition unavailable",
            "collision_streaming_boundaries_for_large_grids": "Not implemented",
            "forcing_phase_coupling_classical_processing_time": "not timed; current target/angle calculations are classical",
            "measurement": "register readout width is recorded; shot-time, readout error, and queue costs are unavailable",
            "postselection_and_retries": "none in exact local simulation; physical retry cost not measured",
            "noise_and_qpu": "Not implemented; no backend or noise model was used",
            "advantage_claim": "none; register width alone does not establish practical quantum advantage",
        },
        "sampling_requirements": "See increment_results/qpu_transport/validation.json for the explicit 1000:1.2 phase-balanced Wilson analysis.",
    }


def write_report(output: Path = DEFAULT_OUTPUT) -> dict[str, object]:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    report = build_report()
    (output / "resource_accounting.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "resource_accounting.csv").open("w", newline="") as handle:
        fieldnames = list(report["cases"][0].keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(report["cases"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = write_report(args.out)
    print(json.dumps({"output": str(args.out), "case_count": len(report["cases"]), "status": report["status"]}, indent=2))


if __name__ == "__main__":
    main()
