"""Compile and verify the signed 4x4 D2Q9 streamer on synthetic graphs.

This study uses local Qiskit transpilation against explicit abstract coupling
maps. It compares identity, hand-paired, and SABRE layouts; it never loads
credentials, queries a backend, or submits a circuit.
"""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm
import two_phase_qiskit_streaming_compile as qiskit_streaming
import two_phase_quantum_streaming as transport
from two_phase_quantum_streaming_validation import initial_state


ROOT = Path(__file__).resolve().parent
BASIS_GATES = ("rz", "sx", "x", "cx")
OPTIMIZATION_LEVEL = 2
SEED_TRANSPILER = 17

# Directed edges are listed in both directions. These are abstract graphs,
# not device Targets or calibrated hardware topologies.
TOPOLOGY_EDGES: dict[str, tuple[tuple[int, int], ...]] = {
    "line10": tuple(
        edge
        for index in range(9)
        for edge in ((index, index + 1), (index + 1, index))
    ),
    "ring10": tuple(
        edge
        for index in range(10)
        for edge in ((index, (index + 1) % 10), ((index + 1) % 10, index))
    ),
    "grid2x5": tuple(
        edge
        for source, target in (
            [(row * 5 + col, row * 5 + col + 1) for row in range(2) for col in range(4)]
            + [(col, col + 5) for col in range(5)]
        )
        for edge in ((source, target), (target, source))
    ),
}

# The logical register order is sign, distribution, x direction, y direction,
# x position, y position. This layout groups each axis's direction and
# position bits together while leaving sign/distribution at the far end.
LAYOUTS: dict[str, tuple[int, ...] | None] = {
    "identity": tuple(range(transport.N_QUBITS)),
    "axis_paired": (8, 9, 2, 3, 6, 7, 0, 1, 4, 5),
    "sabre_automatic": None,
}


def _coupling_map(topology: str) -> object:
    if topology not in TOPOLOGY_EDGES:
        raise ValueError(f"unknown synthetic topology: {topology}")
    from qiskit.transpiler import CouplingMap

    return CouplingMap(couplinglist=list(TOPOLOGY_EDGES[topology]))


def _transpile(
    circuit: object,
    *,
    topology: str | None = None,
    layout: str | None = None,
) -> object:
    from qiskit import transpile

    options: dict[str, object] = {
        "basis_gates": list(BASIS_GATES),
        "optimization_level": OPTIMIZATION_LEVEL,
        "seed_transpiler": SEED_TRANSPILER,
    }
    if topology is not None:
        options["coupling_map"] = _coupling_map(topology)
        if layout not in LAYOUTS:
            raise ValueError(f"unknown initial layout: {layout}")
        requested = LAYOUTS[str(layout)]
        if requested is None:
            options["layout_method"] = "sabre"
        else:
            options["initial_layout"] = list(requested)
    return transpile(circuit, **options)


def _aligned_probabilities(circuit: object) -> np.ndarray:
    """Return transpiled statevector probabilities in source logical order."""
    from qiskit.quantum_info import Statevector

    state = Statevector.from_instruction(
        circuit.remove_final_measurements(inplace=False)
    )
    physical = state.probabilities()
    if circuit.layout is None:
        return physical
    logical_to_physical = circuit.layout.final_index_layout()
    if len(logical_to_physical) != circuit.num_qubits:
        raise AssertionError("final layout does not cover the logical 10-qubit register")
    logical = np.empty_like(physical)
    for logical_index in range(1 << circuit.num_qubits):
        physical_index = sum(
            ((logical_index >> logical_bit) & 1) << physical_bit
            for logical_bit, physical_bit in enumerate(logical_to_physical)
        )
        logical[logical_index] = physical[physical_index]
    return logical


def _check_connectivity(circuit: object, topology: str) -> None:
    allowed = set(TOPOLOGY_EDGES[topology])
    qubit_index = {qubit: index for index, qubit in enumerate(circuit.qubits)}
    for instruction in circuit.data:
        if len(instruction.qubits) != 2:
            continue
        edge = tuple(qubit_index[qubit] for qubit in instruction.qubits)
        if edge not in allowed:
            raise AssertionError(
                f"transpiler emitted nonlocal two-qubit operation {edge} for {topology}"
            )


def _metrics(circuit: object) -> dict[str, object]:
    operations = {
        name: int(count)
        for name, count in circuit.count_ops().items()
        if name != "barrier"
    }
    return {
        "qubits": int(circuit.num_qubits),
        "depth": int(circuit.depth()),
        "gate_count": int(sum(operations.values())),
        "operation_counts": operations,
        "cx_count": int(operations.get("cx", 0)),
        "two_qubit_gate_count": int(
            sum(
                count
                for name, count in operations.items()
                if name in ("cx", "cz", "swap", "ecr")
            )
        ),
        "measurement_instructions_in_compiled_circuit": int(
            operations.get("measure", 0)
        ),
        "terminal_readout_bits_if_all_qubits_measured": int(circuit.num_qubits),
    }


def _layout_record(circuit: object) -> dict[str, object]:
    if circuit.layout is None:
        identity = list(range(circuit.num_qubits))
        return {
            "initial_logical_to_physical": identity,
            "final_logical_to_output_wire": identity,
        }
    layout = circuit.layout
    logical_qubits = sorted(
        layout.input_qubit_mapping,
        key=layout.input_qubit_mapping.__getitem__,
    )
    return {
        "initial_logical_to_physical": [
            int(layout.initial_layout[qubit]) for qubit in logical_qubits
        ],
        "final_logical_to_output_wire": [
            int(value) for value in layout.final_index_layout()
        ],
    }


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    try:
        from qiskit import qpy
    except ImportError as error:
        raise RuntimeError(
            "use /home/aswa/.venvs/qlbm-quantum-20261201/bin/python for Qiskit"
        ) from error

    initial, params = initial_state()
    collided = lbm.collide(initial, params)
    amplitudes, normalization = transport.encode_signed_populations(
        collided.flow, collided.phase
    )
    if abs(normalization - float(np.sum(np.abs(collided.flow)) + np.sum(np.abs(collided.phase)))) > 1e-14:
        raise AssertionError("signed-state L1 normalization is inconsistent")

    preparation = qiskit_streaming.build_circuit(amplitudes)
    preparation_and_stream = qiskit_streaming.build_circuit(
        amplitudes, transport.periodic_streaming_gates()
    )
    expected_stream = transport.apply_streaming(amplitudes)
    logical_expected = {
        "state_preparation": amplitudes,
        "state_preparation_plus_streaming": expected_stream,
    }
    sources = {
        "state_preparation": preparation,
        "state_preparation_plus_streaming": preparation_and_stream,
    }
    generic_circuits = {
        name: _transpile(circuit) for name, circuit in sources.items()
    }
    records: list[dict[str, object]] = []
    routed_circuits: list[object] = []
    probabilities: dict[str, np.ndarray] = {
        "logical_state_preparation": np.abs(amplitudes) ** 2,
        "logical_state_preparation_plus_streaming": np.abs(expected_stream) ** 2,
    }

    for topology in TOPOLOGY_EDGES:
        for layout in LAYOUTS:
            routed_pair = [
                _transpile(circuit, topology=topology, layout=layout)
                for circuit in sources.values()
            ]
            for name, routed in zip(sources, routed_pair, strict=True):
                _check_connectivity(routed, topology)
                actual_probability = _aligned_probabilities(routed)
                expected_probability = np.abs(logical_expected[name]) ** 2
                probability_error = float(
                    np.max(np.abs(actual_probability - expected_probability))
                )
                if probability_error > 2e-8:
                    raise AssertionError(
                        f"{topology}/{layout}/{name} probability error "
                        f"{probability_error:.3e} exceeds 2e-8"
                    )
                if routed.num_qubits != transport.N_QUBITS:
                    raise AssertionError("synthetic transpilation changed register width")
                key = f"{topology}__{layout}__{name}"
                probabilities[key] = actual_probability
                records.append(
                    {
                        "topology": topology,
                        "topology_is_synthetic": True,
                        "layout_name": layout,
                        "circuit": name,
                        "logical_qubits": transport.N_QUBITS,
                        "terminal_readout_bits_if_all_qubits_measured": transport.N_QUBITS,
                        "metrics": _metrics(routed),
                        "unconstrained_generic_metrics": _metrics(
                            generic_circuits[name]
                        ),
                        "cx_delta_vs_unconstrained_generic": int(
                            routed.count_ops().get("cx", 0)
                            - generic_circuits[name].count_ops().get("cx", 0)
                        ),
                        "layout": _layout_record(routed),
                        "max_abs_probability_error_after_layout_alignment": probability_error,
                        "two_qubit_connectivity_verified": True,
                    }
                )
                routed_circuits.append(routed)

    groups: dict[str, dict[str, object]] = {}
    for topology in TOPOLOGY_EDGES:
        for layout in LAYOUTS:
            group = [
                record
                for record in records
                if record["topology"] == topology
                and record["layout_name"] == layout
            ]
            streamed = next(
                record
                for record in group
                if record["circuit"] == "state_preparation_plus_streaming"
            )
            prepared = next(
                record for record in group if record["circuit"] == "state_preparation"
            )
            groups[f"{topology}/{layout}"] = {
                "preparation_cx": prepared["metrics"]["cx_count"],
                "preparation_depth": prepared["metrics"]["depth"],
                "preparation_plus_streaming_cx": streamed["metrics"]["cx_count"],
                "preparation_plus_streaming_depth": streamed["metrics"]["depth"],
                "combined_cx_delta_vs_generic": streamed[
                    "cx_delta_vs_unconstrained_generic"
                ],
                "maximum_probability_error": max(
                    record["max_abs_probability_error_after_layout_alignment"]
                    for record in group
                ),
            }

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "10-qubit signed D2Q9 streaming passed synthetic topology connectivity and ideal-state checks",
        "execution": "local Qiskit 2.6.2 transpilation and ideal Statevector only; no IBM account, backend target, QPU job, or physical measurement",
        "software": {
            "qiskit": importlib.metadata.version("qiskit"),
            "numpy": np.__version__,
        },
        "grid": [4, 4],
        "logical_qubits": transport.N_QUBITS,
        "measurement_model": {
            "measurement_instructions_in_compiled_circuits": 0,
            "terminal_readout_bits_if_all_qubits_measured": transport.N_QUBITS,
        },
        "state_preparation_scope": "classically known post-collision signed populations loaded with Qiskit StatePreparation; not general data loading",
        "streaming_scope": "8 logical multi-controlled-X operations implementing periodic streaming; no collision or force update in the quantum circuit",
        "transpilation": {
            "basis_gates": list(BASIS_GATES),
            "optimization_level": OPTIMIZATION_LEVEL,
            "seed_transpiler": SEED_TRANSPILER,
            "routing": True,
            "synthetic_only": True,
            "real_backend_target": None,
            "topologies": {
                name: {
                    "nodes": transport.N_QUBITS,
                    "directed_edges": [list(edge) for edge in edges],
                }
                for name, edges in TOPOLOGY_EDGES.items()
            },
            "layouts_logical_to_physical": {
                name: list(layout) if layout is not None else "Qiskit SABRE automatic layout"
                for name, layout in LAYOUTS.items()
            },
        },
        "circuit_count": len(records),
        "group_summary": groups,
        "circuits": records,
        "maximum_aligned_probability_error": max(
            record["max_abs_probability_error_after_layout_alignment"]
            for record in records
        ),
        "probability_error_tolerance": 2e-8,
        "verification": "each compiled circuit's 10-qubit computational-basis probabilities were aligned through final_index_layout and compared with the logical state; every two-qubit gate was checked against its synthetic graph",
        "interpretation_limits": [
            "line, ring, and 2x5 grid are synthetic bidirectional graphs, not backend Targets",
            "cx deltas compare separately transpiled circuits and are not literal SWAP counts",
            "counts omit readout error, noise, scheduling, crosstalk, calibration, queue, and device-specific gate durations",
            "StatePreparation uses classically known amplitudes, so it is not a scalable general-purpose loading algorithm",
            "collision, capillary/chemical-potential evaluation, measurement reconstruction, and finite-shot global corrections remain classical",
            "no physical QPU result or quantum advantage is claimed",
        ],
        "raw_arrays": "aligned_probabilities.npz",
        "qpy_files": ["routed_circuits.qpy"],
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "routed_circuits.qpy").open("wb") as handle:
        qpy.dump(routed_circuits, handle)
    np.savez_compressed(output / "aligned_probabilities.npz", **probabilities)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# 10-qubit signed D2Q9 synthetic topology study\n\n"
        "This artifact transpiles known-state preparation and preparation-plus-streaming circuits onto hand-defined line, ring, and 2x5-grid connectivity graphs. It tests identity, axis-paired, and SABRE layouts; verifies every two-qubit instruction uses a graph edge; and compares aligned ideal Statevector probabilities with the logical reference within the recorded tolerance. The circuits have no measurement instructions; the 10 classical readout bits per shot describe an assumed terminal measurement of the full register. The graphs are synthetic and do not represent a backend Target. Qiskit StatePreparation uses classically known amplitudes, and all collision/force updates remain classical. There is no noise, backend, QPU job, or physical measurement. See `validation.json` for per-circuit depth and gate counts, `routed_circuits.qpy` for transpiled circuits, and `aligned_probabilities.npz` for probability vectors.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-qiskit-topology-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_qiskit_topology" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "circuit_count": report["circuit_count"],
                "maximum_aligned_probability_error": report[
                    "maximum_aligned_probability_error"
                ],
                "group_summary": report["group_summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
