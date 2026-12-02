"""Synthesize the generalized 8x8 signed D2Q9 streamer on synthetic graphs.

This compiles the streaming block plus a small product-state probe, not the
classically known L1 population state. The graphs are abstract coupling maps;
no credentials, backend target, or QPU job are used.
"""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path

import numpy as np

import two_phase_quantum_streaming as transport


ROOT = Path(__file__).resolve().parent
LAYOUT = transport.GridLayout(nx=8, ny=8)
BASIS_GATES = ("rz", "sx", "x", "cx")
OPTIMIZATION_LEVEL = 2
SEED_TRANSPILER = 17
PROBABILITY_TOLERANCE = 2e-8


def _bidirected(edges: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    return tuple(edge for source, target in edges for edge in ((source, target), (target, source)))


TOPOLOGY_EDGES: dict[str, tuple[tuple[int, int], ...]] = {
    "line12": _bidirected([(index, index + 1) for index in range(11)]),
    "ring12": _bidirected(
        [(index, (index + 1) % 12) for index in range(12)]
    ),
    "grid3x4": _bidirected(
        [(row * 4 + col, row * 4 + col + 1) for row in range(3) for col in range(3)]
        + [(row * 4 + col, (row + 1) * 4 + col) for row in range(2) for col in range(4)]
    ),
}

# Logical qubit -> physical node. The hand layout keeps the two direction
# bits beside their coordinate increment chain on the 3x4 graph.
LAYOUTS: dict[str, tuple[int, ...] | None] = {
    "identity": tuple(range(LAYOUT.n_qubits)),
    "axis_paired": (6, 11, 0, 1, 4, 8, 2, 3, 7, 5, 9, 10),
    "sabre_automatic": None,
}


def _probe_angles() -> np.ndarray:
    rng = np.random.default_rng(20261202)
    return rng.uniform(0.35, 2.45, size=LAYOUT.n_qubits)


def _probe_amplitudes(angles: np.ndarray) -> np.ndarray:
    """Return a deterministic nonuniform product state for permutation checks."""
    indices = np.arange(LAYOUT.state_dimension)
    amplitudes = np.ones(LAYOUT.state_dimension, dtype=np.complex128)
    for qubit, angle in enumerate(angles):
        bit_is_one = ((indices >> qubit) & 1).astype(bool)
        amplitudes *= np.where(
            bit_is_one,
            np.sin(angle / 2.0),
            np.cos(angle / 2.0),
        )
    amplitudes /= np.linalg.norm(amplitudes)
    return amplitudes


def _probe_circuit(angles: np.ndarray) -> object:
    """Prepare a 12 one-qubit product-state probe and apply logical streaming."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import XGate

    circuit = QuantumCircuit(LAYOUT.n_qubits)
    for qubit, angle in enumerate(angles):
        circuit.ry(float(angle), qubit)
    circuit.barrier()
    for gate in transport.periodic_streaming_gates(LAYOUT):
        control_state = sum(value << bit for bit, value in enumerate(gate.values))
        operation = XGate().control(
            len(gate.controls), ctrl_state=control_state, annotated=True
        )
        circuit.append(operation, [*gate.controls, gate.target])
    return circuit


def _coupling_map(topology: str) -> object:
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
    """Align output probability labels with the source logical register."""
    from qiskit.quantum_info import Statevector

    state = Statevector.from_instruction(
        circuit.remove_final_measurements(inplace=False)
    )
    physical = state.probabilities()
    if circuit.layout is None:
        return physical
    logical_to_physical = circuit.layout.final_index_layout()
    if len(logical_to_physical) != LAYOUT.n_qubits:
        raise AssertionError("final layout does not cover the 12-qubit register")
    logical = np.empty_like(physical)
    for logical_index in range(LAYOUT.state_dimension):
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

    probe_angles = _probe_angles()
    source_amplitudes = _probe_amplitudes(probe_angles)
    source_circuit = _probe_circuit(probe_angles)
    gates = transport.periodic_streaming_gates(LAYOUT)
    expected_amplitudes = transport.apply_streaming(
        source_amplitudes, gates, LAYOUT
    )
    expected_probabilities = np.abs(expected_amplitudes) ** 2
    generic = _transpile(source_circuit)
    records: list[dict[str, object]] = []
    routed_circuits: list[object] = []
    aligned: dict[str, np.ndarray] = {
        "logical_expected": expected_probabilities,
        "generic": _aligned_probabilities(generic),
    }
    generic_error = float(np.max(np.abs(aligned["generic"] - expected_probabilities)))
    if generic_error > PROBABILITY_TOLERANCE:
        raise AssertionError(
            f"generic 12-qubit probability error {generic_error:.3e} exceeds "
            f"{PROBABILITY_TOLERANCE:.1e}"
        )

    for topology in TOPOLOGY_EDGES:
        for layout_name in LAYOUTS:
            routed = _transpile(
                source_circuit,
                topology=topology,
                layout=layout_name,
            )
            if routed.num_qubits != LAYOUT.n_qubits:
                raise AssertionError("synthetic transpilation changed register width")
            _check_connectivity(routed, topology)
            probability = _aligned_probabilities(routed)
            error = float(np.max(np.abs(probability - expected_probabilities)))
            if error > PROBABILITY_TOLERANCE:
                raise AssertionError(
                    f"{topology}/{layout_name} probability error {error:.3e} "
                    f"exceeds {PROBABILITY_TOLERANCE:.1e}"
                )
            key = f"{topology}__{layout_name}"
            aligned[key] = probability
            generic_metrics = _metrics(generic)
            metrics = _metrics(routed)
            records.append(
                {
                    "topology": topology,
                    "topology_is_synthetic": True,
                    "layout_name": layout_name,
                    "logical_qubits": LAYOUT.n_qubits,
                    "streaming_logical_controlled_x_operations": len(gates),
                    "streaming_max_controls": max(len(gate.controls) for gate in gates),
                    "probe_state_preparation": "12 single-qubit RY gates; not population state preparation",
                    "metrics": metrics,
                    "unconstrained_generic_metrics": generic_metrics,
                    "cx_delta_vs_unconstrained_generic": int(
                        metrics["cx_count"] - generic_metrics["cx_count"]
                    ),
                    "layout": _layout_record(routed),
                    "max_abs_probability_error_after_layout_alignment": error,
                    "two_qubit_connectivity_verified": True,
                }
            )
            routed_circuits.append(routed)

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "12-qubit 8x8 logical D2Q9 streaming passed synthetic topology connectivity and ideal-state checks",
        "execution": "local Qiskit 2.6.2 transpilation and ideal Statevector only; no IBM account, backend target, QPU job, or physical measurement",
        "software": {
            "qiskit": importlib.metadata.version("qiskit"),
            "numpy": np.__version__,
        },
        "grid": list(LAYOUT.shape),
        "logical_qubits": LAYOUT.n_qubits,
        "valid_population_labels": LAYOUT.nx * LAYOUT.ny * 9 * 2 * 2,
        "padded_labels": LAYOUT.state_dimension
        - LAYOUT.nx * LAYOUT.ny * 9 * 2 * 2,
        "logical_streaming": {
            "controlled_x_operations": len(gates),
            "control_counts": [len(gate.controls) for gate in gates],
            "maximum_controls": max(len(gate.controls) for gate in gates),
            "work_ancillas": 0,
        },
        "probe_state": "deterministic 12-qubit product state created with 12 RY gates; not the population state",
        "transpilation": {
            "basis_gates": list(BASIS_GATES),
            "optimization_level": OPTIMIZATION_LEVEL,
            "seed_transpiler": SEED_TRANSPILER,
            "probability_error_tolerance": PROBABILITY_TOLERANCE,
            "synthetic_only": True,
            "real_backend_target": None,
            "topologies": {
                name: {
                    "nodes": LAYOUT.n_qubits,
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
        "generic_metrics": _metrics(generic),
        "circuits": records,
        "maximum_aligned_probability_error": max(
            [generic_error]
            + [record["max_abs_probability_error_after_layout_alignment"] for record in records]
        ),
        "verification": "Qiskit 12-qubit product-state probe plus streaming probabilities are aligned through final_index_layout and checked against the NumPy logical permutation; each two-qubit instruction is checked against its synthetic graph",
        "interpretation_limits": [
            "line, ring, and 3x4 grid are abstract synthetic graphs, not backend Targets",
            "the 12 RY gates create only a verification probe, not classically known L1-normalized population data",
            "the reported two-qubit costs cover the streaming block; general population state preparation is not included",
            "counts omit readout error, noise, scheduling, crosstalk, calibration, queue, and device-specific gate durations",
            "collision, capillary/chemical-potential evaluation, measurement reconstruction, and finite-shot global corrections remain classical",
            "no physical QPU result or quantum advantage is claimed",
        ],
        "raw_arrays": "aligned_probabilities.npz",
        "qpy_file": "routed_circuits.qpy",
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "routed_circuits.qpy").open("wb") as handle:
        qpy.dump(routed_circuits, handle)
    np.savez_compressed(output / "aligned_probabilities.npz", **aligned)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        "# 12-qubit 8x8 signed D2Q9 synthetic topology study\n\n"
        "This experiment transpiles the generalized 8x8 periodic streaming permutation to synthetic line12, ring12, and grid3x4 graphs using identity, axis-paired, and SABRE layouts. Each circuit uses a 12-single-qubit RY product state as a probability probe, not a population state; the only two-qubit work is the controlled-X streaming block. The experiment checks aligned ideal probabilities and graph connectivity after routing. State preparation of signed LBM populations, collision, finite-shot noise, and hardware costs are not included. No backend target, noise model, QPU job, or physical measurement was used. See `validation.json` for per-circuit counts and `routed_circuits.qpy` / `aligned_probabilities.npz` for the compiled circuits and checks.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime(
        "two-phase-qiskit-scaled-topology-%Y%m%dT%H%M%SZ"
    )
    output = ROOT / "increment_results" / "two_phase_qiskit_scaled_topology" / stamp
    report = run(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "software": report["software"],
                "logical_streaming": report["logical_streaming"],
                "maximum_aligned_probability_error": report[
                    "maximum_aligned_probability_error"
                ],
                "circuits": [
                    {
                        "topology": record["topology"],
                        "layout": record["layout_name"],
                        "cx_count": record["metrics"]["cx_count"],
                        "depth": record["metrics"]["depth"],
                        "probability_error": record[
                            "max_abs_probability_error_after_layout_alignment"
                        ],
                    }
                    for record in report["circuits"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
