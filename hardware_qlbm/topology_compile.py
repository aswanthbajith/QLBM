"""Compile D1Q3 transport circuits against explicitly synthetic topologies.

This experiment measures the sensitivity of the complete preparation,
streaming, and terminal-measurement circuits to a few five-qubit coupling
graphs and initial layouts. The graphs are not IBM backend targets and the
results are not physical-device cost estimates.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import qpu_compile as generic


ROOT = Path(__file__).resolve().parent
TOPOLOGY_EDGES: dict[str, tuple[tuple[int, int], ...]] = {
    "line5": (
        (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (3, 4), (4, 3),
    ),
    "ring5": (
        (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (3, 4), (4, 3),
        (4, 0), (0, 4),
    ),
}
LAYOUTS: dict[str, tuple[int, ...] | None] = {
    "identity": (0, 1, 2, 3, 4),
    # Logical q3/q4 (position) map to physical 0/1; q1/q2 (velocity)
    # map to 2/3; q0 (phase) maps to 4.
    "position_and_velocity_adjacent": (4, 2, 3, 0, 1),
    "sabre_automatic": None,
}
OPTIMIZATION_LEVEL = 2
SEED_TRANSPILER = 17


def coupling_map(topology: str) -> object:
    """Build a bidirectional synthetic Qiskit CouplingMap."""
    if topology not in TOPOLOGY_EDGES:
        raise ValueError(f"unknown synthetic topology: {topology}")
    from qiskit.transpiler import CouplingMap

    return CouplingMap(couplinglist=list(TOPOLOGY_EDGES[topology]))


def transpile_one(
    circuit: object,
    topology: str,
    layout: str,
    optimization_level: int = OPTIMIZATION_LEVEL,
    seed_transpiler: int = SEED_TRANSPILER,
) -> object:
    """Transpile one circuit to the generic basis under a synthetic graph."""
    try:
        from qiskit import transpile
    except ImportError as error:
        raise RuntimeError("install hardware_qlbm/qpu-requirements.txt in the optional SDK environment") from error
    if layout not in LAYOUTS:
        raise ValueError(f"unknown initial layout: {layout}")
    options: dict[str, object] = {
        "basis_gates": list(generic.BASIS_GATES),
        "coupling_map": coupling_map(topology),
        "optimization_level": optimization_level,
        "seed_transpiler": seed_transpiler,
    }
    requested_layout = LAYOUTS[layout]
    if requested_layout is None:
        options["layout_method"] = "sabre"
    else:
        options["initial_layout"] = list(requested_layout)
    return transpile(circuit, **options)


def probabilities_in_logical_order(circuit: object) -> np.ndarray:
    """Undo the final wire permutation when reading a transpiled statevector."""
    from qiskit.quantum_info import Statevector

    unitary_circuit = circuit.remove_final_measurements(inplace=False)
    physical_probabilities = Statevector.from_instruction(unitary_circuit).probabilities()
    if circuit.layout is None:
        return physical_probabilities
    logical_to_physical = circuit.layout.final_index_layout()
    if len(logical_to_physical) != circuit.num_qubits:
        raise AssertionError("transpiler final layout does not cover every input qubit")
    logical_probabilities = np.empty_like(physical_probabilities)
    for logical_index in range(1 << circuit.num_qubits):
        physical_index = sum(
            ((logical_index >> logical_qubit) & 1) << physical_qubit
            for logical_qubit, physical_qubit in enumerate(logical_to_physical)
        )
        logical_probabilities[logical_index] = physical_probabilities[physical_index]
    return logical_probabilities


def assert_two_qubit_connectivity(circuit: object, topology: str) -> None:
    """Fail if any emitted two-qubit operation violates the graph."""
    allowed = set(TOPOLOGY_EDGES[topology])
    index = {qubit: position for position, qubit in enumerate(circuit.qubits)}
    for instruction in circuit.data:
        if len(instruction.qubits) != 2:
            continue
        edge = tuple(index[qubit] for qubit in instruction.qubits)
        if edge not in allowed:
            raise AssertionError(f"two-qubit operation on non-edge {edge} for {topology}")


def _record_metrics(circuit: object) -> dict[str, object]:
    metrics = generic.circuit_metrics(circuit)
    metrics["cx_count"] = int(circuit.count_ops().get("cx", 0))
    metrics["measurement_count"] = int(circuit.count_ops().get("measure", 0))
    return metrics


def compile_topology_sweep() -> tuple[dict[str, object], list[object], list[dict[str, object]]]:
    """Compile all 12 cases, both preparation variants, two graphs and layouts."""
    try:
        from qiskit import transpile
    except ImportError as error:
        raise RuntimeError("install hardware_qlbm/qpu-requirements.txt in the optional SDK environment") from error

    base_report, logical, generic_logical, stateprep, generic_stateprep, specs = generic.compile_suite()
    source_circuits = logical + stateprep
    generic_circuits = generic_logical + generic_stateprep
    total_circuits: list[object] = []
    records: list[dict[str, object]] = []

    for topology in TOPOLOGY_EDGES:
        for layout_name, requested_layout in LAYOUTS.items():
            transpile_options: dict[str, object] = {
                "basis_gates": list(generic.BASIS_GATES),
                "coupling_map": coupling_map(topology),
                "optimization_level": OPTIMIZATION_LEVEL,
                "seed_transpiler": SEED_TRANSPILER,
            }
            if requested_layout is None:
                transpile_options["layout_method"] = "sabre"
            else:
                transpile_options["initial_layout"] = list(requested_layout)
            compiled = transpile(source_circuits, **transpile_options)
            if len(compiled) != len(source_circuits):
                raise AssertionError("transpiler returned the wrong circuit count")

            for index, (spec, source, unconstrained, routed) in enumerate(
                zip(specs + specs, source_circuits, generic_circuits, compiled, strict=True)
            ):
                variant = "existing_multiplexed_ry" if index < len(specs) else "known_state_statepreparation"
                case_index = index if index < len(specs) else index - len(specs)
                expected_probability = np.asarray(spec["ideal_probability"], dtype=np.float64)
                actual_probability = probabilities_in_logical_order(routed)
                probability_error = float(np.max(np.abs(actual_probability - expected_probability)))
                np.testing.assert_allclose(actual_probability, expected_probability, rtol=1e-10, atol=1e-12)
                assert_two_qubit_connectivity(routed, topology)

                metrics = _record_metrics(routed)
                generic_metrics = _record_metrics(unconstrained)
                if routed.layout is not None:
                    logical_qubits = sorted(
                        routed.layout.input_qubit_mapping,
                        key=routed.layout.input_qubit_mapping.__getitem__,
                    )
                    selected_initial_layout = [
                        int(routed.layout.initial_layout[qubit]) for qubit in logical_qubits
                    ]
                else:
                    selected_initial_layout = list(range(routed.num_qubits))
                final_layout = (
                    routed.layout.final_index_layout()
                    if routed.layout is not None
                    else list(range(routed.num_qubits))
                )
                records.append({
                    "topology": topology,
                    "topology_is_synthetic": True,
                    "initial_layout_name": layout_name,
                    "requested_initial_layout_logical_to_physical": (
                        list(requested_layout) if requested_layout is not None else None
                    ),
                    "selected_initial_layout_logical_to_physical": selected_initial_layout,
                    "final_layout_logical_to_output_wire": list(final_layout),
                    "scenario": spec["scenario"],
                    "name": spec["name"],
                    "steps": spec["steps"],
                    "preparation_variant": variant,
                    "phase_masses": spec["phase_masses"],
                    "logical_circuit_index": case_index,
                    "measurement_count": metrics["measurement_count"],
                    "postselection_used": False,
                    "synthetic_topology_metrics": metrics,
                    "unconstrained_generic_metrics": generic_metrics,
                    "two_qubit_gate_delta_vs_unconstrained_generic": (
                        metrics["two_qubit_gate_count"] - generic_metrics["two_qubit_gate_count"]
                    ),
                    "cx_delta_vs_unconstrained_generic": metrics["cx_count"] - generic_metrics["cx_count"],
                    "statevector_probability_max_abs_error_after_layout_alignment": probability_error,
                })
                total_circuits.append(routed)

    groups: dict[str, dict[str, object]] = {}
    for topology in TOPOLOGY_EDGES:
        for layout_name in LAYOUTS:
            for variant in ("existing_multiplexed_ry", "known_state_statepreparation"):
                group = [
                    row for row in records
                    if row["topology"] == topology
                    and row["initial_layout_name"] == layout_name
                    and row["preparation_variant"] == variant
                ]
                key = f"{topology}/{layout_name}/{variant}"
                groups[key] = {
                    "circuit_count": len(group),
                    "mean_cx_count": float(np.mean([
                        row["synthetic_topology_metrics"]["cx_count"] for row in group
                    ])),
                    "mean_unconstrained_generic_cx_count": float(np.mean([
                        row["unconstrained_generic_metrics"]["cx_count"] for row in group
                    ])),
                    "mean_cx_delta_vs_unconstrained_generic": float(np.mean([
                        row["cx_delta_vs_unconstrained_generic"] for row in group
                    ])),
                    "max_depth_excluding_measurements": max(
                        row["synthetic_topology_metrics"]["depth_excluding_terminal_measurements"]
                        for row in group
                    ),
                    "max_statevector_probability_error": max(
                        row["statevector_probability_max_abs_error_after_layout_alignment"]
                        for row in group
                    ),
                }

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Locally verified synthetic topology sensitivity study",
        "execution": "Local Qiskit transpilation and ideal Statevector only; no IBM account, backend target, QPU job, or physical measurement",
        "scope": "Complete state-preparation, uninterrupted streaming, and terminal-measurement circuits; both existing and classically known-state preparation variants",
        "source_generic_compilation_status": base_report["status"],
        "circuit_count": len(records),
        "logical_case_count": len(specs),
        "preparation_variants": ["existing_multiplexed_ry", "known_state_statepreparation"],
        "topologies": {
            name: {
                "directed_edges": [list(edge) for edge in edges],
                "nodes": 5,
                "is_synthetic": True,
            }
            for name, edges in TOPOLOGY_EDGES.items()
        },
        "initial_layouts_logical_to_physical": {
            name: list(layout) if layout is not None else "Qiskit SABRE layout_method; chosen mapping saved per circuit"
            for name, layout in LAYOUTS.items()
        },
        "compilation": {
            "basis_gates": list(generic.BASIS_GATES),
            "optimization_level": OPTIMIZATION_LEVEL,
            "seed_transpiler": SEED_TRANSPILER,
            "coupling_map_source": "hand-defined abstract line/ring graphs, not a backend Target",
            "routing_performed": True,
            "physical_backend_mapping": False,
            "scheduling_performed": False,
            "reported_routing_comparison": "difference in final two-qubit and CX counts relative to the same circuit's unconstrained generic-basis compilation; this is a compiler output delta, not a literal SWAP count",
            "postselection": "none; terminal measurements retained and invalid outcomes are not removed",
            "limitations": [
                "Synthetic graph results do not model a real backend's connectivity, directionality, native gates, calibration, or error rates.",
                "No backend Target was available; official Qiskit guidance prefers a Target for heterogeneous device constraints.",
                "CX deltas include the effects of constrained synthesis and optimization and must not be interpreted as exact SWAP counts.",
                "The state-preparation alternative assumes the initial populations are classically known.",
            ],
        },
        "group_summary": groups,
        "circuits": records,
        "max_statevector_probability_abs_error_after_layout_alignment": max(
            row["statevector_probability_max_abs_error_after_layout_alignment"] for row in records
        ),
        "qiskit_documentation": [
            "https://quantum.cloud.ibm.com/docs/en/qiskit/transpiler-stages",
            "https://quantum.cloud.ibm.com/docs/en/qiskit/represent-quantum-computers",
        ],
        "transpiled_circuits": "topology_transpiled.qpy",
        "source_specs": "topology_specs.json",
    }
    return report, total_circuits, specs


def write_sweep(output: Path) -> dict[str, object]:
    """Run and save the complete topology sweep without overwriting outputs."""
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output path: {output}")
    report, circuits, specs = compile_topology_sweep()
    output.mkdir(parents=True, exist_ok=False)
    from qiskit import qpy

    with (output / "topology_transpiled.qpy").open("wb") as handle:
        qpy.dump(circuits, handle)
    (output / "topology_specs.json").write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    (output / "topology_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Synthetic D1Q3 topology compilation study\n\n"
        "This experiment compiles the complete five-qubit preparation, uninterrupted periodic streaming, and terminal-measurement circuits against hand-defined five-node line and ring coupling graphs. It records two explicit logical-to-physical starting layouts and compares final CX/two-qubit counts and depth with the unconstrained generic-basis compilation. Ideal Statevector probabilities are checked after applying the transpiler's final wire permutation.\n\n"
        "These graphs are synthetic and are not IBM backend targets. The results are topology sensitivity data only; they do not establish native gate costs, calibration, noise, hardware execution, or quantum advantage. The reported CX delta is not a literal SWAP count. See `topology_validation.json` for settings, per-circuit mappings, raw QPY circuits, and limitations.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new output path; existing paths are never overwritten")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("topology-proxy-%Y%m%dT%H%M%SZ")
    output = args.out or ROOT / "increment_results" / "topology_compile" / stamp
    report = write_sweep(output)
    print(json.dumps({
        "output": str(output),
        "circuit_count": report["circuit_count"],
        "topologies": list(report["topologies"]),
        "layout_names": list(report["initial_layouts_logical_to_physical"]),
        "max_statevector_probability_error": report["max_statevector_probability_abs_error_after_layout_alignment"],
        "execution": report["execution"],
    }, indent=2))


if __name__ == "__main__":
    main()
