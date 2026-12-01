"""Compile the five-qubit D1Q3 suite to a generic Qiskit basis locally.

This module intentionally does not query an account or select a backend. The
generic-basis numbers are SDK synthesis results, not native hardware costs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np

import qpu_transport as qt
from qpu import append_gates, build


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT / "increment_results" / "native_compile"
BASIS_GATES = ("rz", "sx", "x", "cx")
OPTIMIZATION_LEVEL = 2
SEED_TRANSPILER = 17


def circuit_metrics(circuit: object) -> dict[str, object]:
    """Return gate and depth metrics, separating terminal measurements."""
    operations = [item for item in circuit.data if item.operation.name != "barrier"]
    quantum = circuit.remove_final_measurements(inplace=False)
    counts = dict(circuit.count_ops())
    gate_counts = {name: int(count) for name, count in counts.items() if name != "measure"}
    two_qubit = [item for item in operations if len(item.qubits) == 2]
    return {
        "width_qubits": int(circuit.num_qubits),
        "classical_bits": int(circuit.num_clbits),
        "depth_excluding_terminal_measurements": int(quantum.depth()),
        "depth_including_measurements": int(circuit.depth()),
        "gate_count_excluding_measurements": int(sum(gate_counts.values())),
        "one_qubit_gate_count": int(sum(1 for item in operations
                                         if item.operation.name != "measure" and len(item.qubits) == 1)),
        "two_qubit_gate_count": len(two_qubit),
        "two_qubit_gate_names": sorted({item.operation.name for item in two_qubit}),
        "swap_count": int(counts.get("swap", 0)),
        "operation_counts": {name: int(count) for name, count in counts.items()},
    }


def build_stateprep_circuit(spec: dict[str, object]) -> object:
    """Use exact Qiskit StatePreparation, then the same uninterrupted stream."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation

    populations = qt.make_populations(tuple(spec["phase_masses"]))
    probability = qt.e.encode(qt.c.flat1(populations), balanced=True)
    circuit = QuantumCircuit(5, 5)
    circuit.append(StatePreparation(np.sqrt(probability)), range(5))
    append_gates(circuit, qt.e.periodic() * int(spec["steps"]))
    circuit.measure(range(5), range(5))
    return circuit


def compile_suite(
    optimization_level: int = OPTIMIZATION_LEVEL,
    seed_transpiler: int = SEED_TRANSPILER,
) -> tuple[dict[str, object], list[object], list[object], list[object], list[object], list[dict[str, object]]]:
    """Compare current and alternative exact state preparation on all cases."""
    try:
        from qiskit import transpile
        from qiskit.quantum_info import Statevector
    except ImportError as error:
        raise RuntimeError("install hardware_qlbm/qpu-requirements.txt in the optional SDK environment") from error

    specs, validation, _arrays = qt.prepare_suite()
    logical_circuits = [build(5, spec["gates"]) for spec in specs]
    stateprep_circuits = [build_stateprep_circuit(spec) for spec in specs]
    ideal_probability_errors: list[float] = []
    stateprep_probability_errors: list[float] = []
    stateprep_amplitude_errors: list[float] = []
    for spec, circuit in zip(specs, logical_circuits, strict=True):
        state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
        actual = state.probabilities()
        expected = np.asarray(spec["ideal_probability"], dtype=np.float64)
        error = float(np.max(np.abs(actual - expected)))
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        ideal_probability_errors.append(error)
    for spec, circuit in zip(specs, stateprep_circuits, strict=True):
        state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
        actual = state.probabilities()
        expected = np.asarray(spec["ideal_probability"], dtype=np.float64)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        stateprep_probability_errors.append(float(np.max(np.abs(actual - expected))))
        expected_amplitude = np.sqrt(expected)
        overlap = np.vdot(expected_amplitude, state.data)
        phase = overlap / abs(overlap) if abs(overlap) > 0 else 1.0
        stateprep_amplitude_errors.append(float(np.max(np.abs(state.data * np.conjugate(phase) - expected_amplitude))))

    transpiled_circuits = transpile(
        logical_circuits,
        basis_gates=list(BASIS_GATES),
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
    )
    transpiled_stateprep_circuits = transpile(
        stateprep_circuits,
        basis_gates=list(BASIS_GATES),
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
    )
    records: list[dict[str, object]] = []
    for spec, logical, transpiled, stateprep, transpiled_stateprep, probability_error, stateprep_probability_error, amplitude_error in zip(
        specs, logical_circuits, transpiled_circuits, stateprep_circuits,
        transpiled_stateprep_circuits, ideal_probability_errors,
        stateprep_probability_errors, stateprep_amplitude_errors, strict=True
    ):
        records.append(
            {
                "name": spec["name"],
                "scenario": spec["scenario"],
                "steps": spec["steps"],
                "phase_masses": spec["phase_masses"],
                "measurement_bits": spec["measurement_bits"],
                "custom_logical_resources": spec["logical_resources"],
                "qiskit_untranspiled_metrics": circuit_metrics(logical),
                "generic_basis_metrics": circuit_metrics(transpiled),
                "stateprep_alternative_logical_metrics": circuit_metrics(stateprep),
                "stateprep_alternative_generic_basis_metrics": circuit_metrics(transpiled_stateprep),
                "statevector_probability_max_abs_error": probability_error,
                "stateprep_alternative_probability_max_abs_error": stateprep_probability_error,
                "stateprep_alternative_amplitude_max_abs_error_after_global_phase": amplitude_error,
                "classical_reference_probability": spec["classical_reference_probability"],
                "classical_reference_populations_x_v_phase": spec["classical_reference_populations_x_v_phase"],
            }
        )

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution": "local Qiskit transpilation and statevector verification; no account or backend queried; no QPU job",
        "status": "Locally verified",
        "python_version": platform.python_version(),
        "packages": {
            "qiskit": importlib.metadata.version("qiskit"),
            "qiskit_ibm_runtime": importlib.metadata.version("qiskit-ibm-runtime"),
            "numpy": np.__version__,
        },
        "suite": {
            "case_count": len(specs),
            "streaming_cases": "0, 1, 2, and 3 consecutive periodic steps for each of three phase-mass scenarios",
            "classical_updates_between_streaming_gates": False,
            "measurement": "terminal only; each step count is a separate circuit prepared from the common initial field",
            "logical_reference_status": validation["status"],
        },
        "compilation": {
            "kind": "generic basis decomposition, with no backend Target or coupling map",
            "basis_gates": list(BASIS_GATES),
            "optimization_level": optimization_level,
            "seed_transpiler": seed_transpiler,
            "coupling_map": None,
            "physical_qubit_mapping": None,
            "routing_performed": False,
            "routing_swaps": None,
            "target_native_two_qubit_gate_count": None,
            "generic_basis_two_qubit_gate": "cx; this is not claimed to be a selected backend's native gate",
            "limitations": [
                "No connectivity constraint was supplied, so no physical layout or routing overhead is measured.",
                "Generic-basis CX counts and depth are SDK synthesis results, not backend-native resource estimates.",
                "No gate-noise model, calibration, backend queue, or physical execution was used.",
            ],
        },
        "state_preparation_comparison": {
            "existing": "binary-tree multiplexed controlled-Ry gate list from experiment.prep",
            "alternative": "Qiskit StatePreparation for the known phase-balanced initial amplitudes, followed by the same coherent stream permutation",
            "alternative_is_exact": True,
            "initial_state_depends_on_classically_known_populations": True,
            "intermediate_population_measurement_or_repreparation": False,
            "generic_basis_cx_existing_min_max": [
                min(record["generic_basis_metrics"]["operation_counts"].get("cx", 0) for record in records),
                max(record["generic_basis_metrics"]["operation_counts"].get("cx", 0) for record in records),
            ],
            "generic_basis_cx_alternative_min_max": [
                min(record["stateprep_alternative_generic_basis_metrics"]["operation_counts"].get("cx", 0) for record in records),
                max(record["stateprep_alternative_generic_basis_metrics"]["operation_counts"].get("cx", 0) for record in records),
            ],
            "mean_generic_basis_cx_reduction_fraction": float(1.0 - np.mean([
                record["stateprep_alternative_generic_basis_metrics"]["operation_counts"].get("cx", 0)
                for record in records
            ]) / np.mean([
                record["generic_basis_metrics"]["operation_counts"].get("cx", 0)
                for record in records
            ])),
        },
        "circuits": records,
        "max_statevector_probability_abs_error": max(ideal_probability_errors, default=0.0),
        "max_stateprep_alternative_probability_abs_error": max(stateprep_probability_errors, default=0.0),
        "max_stateprep_alternative_amplitude_abs_error_after_global_phase": max(stateprep_amplitude_errors, default=0.0),
    }
    return report, logical_circuits, list(transpiled_circuits), stateprep_circuits, list(transpiled_stateprep_circuits), specs


def write_compilation(output: Path) -> dict[str, object]:
    """Compile and save QPY circuits and JSON source/reference records safely."""
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output path: {output}")
    report, logical, transpiled, stateprep, transpiled_stateprep, specs = compile_suite()
    output.mkdir(parents=True, exist_ok=False)
    from qiskit import qpy

    with (output / "logical.qpy").open("wb") as handle:
        qpy.dump(logical, handle)
    with (output / "generic_basis_transpiled.qpy").open("wb") as handle:
        qpy.dump(transpiled, handle)
    with (output / "stateprep_alternative_logical.qpy").open("wb") as handle:
        qpy.dump(stateprep, handle)
    with (output / "stateprep_alternative_generic_basis.qpy").open("wb") as handle:
        qpy.dump(transpiled_stateprep, handle)
    (output / "circuit_specs.json").write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    (output / "compilation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Local generic-basis Qiskit compilation\n\n"
        "These twelve D1Q3 circuits compare the existing binary-tree controlled-Ry preparation with Qiskit's exact StatePreparation, then transpile both to `rz`, `sx`, `x`, and `cx` without a backend target, coupling map, or physical-qubit mapping. "
        "The alternative applies one known initial state and then the same uninterrupted streaming operations. The report's CX counts and depths are generic synthesis measurements, not native hardware costs. "
        "The circuit suite contains state preparation, zero through three uninterrupted streaming steps, and terminal measurement; each step count is a separate circuit. "
        "No account was queried and no QPU job was submitted. See `compilation.json` for exact package versions, settings, per-circuit metrics, and limitations.\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new output directory; an existing path is never overwritten")
    args = parser.parse_args()
    if args.out is None:
        stamp = datetime.now(timezone.utc).strftime("qiskit-%Y%m%dT%H%M%SZ")
        output = DEFAULT_OUTPUT_ROOT / f"{stamp}-runtime-{importlib.metadata.version('qiskit-ibm-runtime')}"
    else:
        output = args.out
    report = write_compilation(output)
    print(json.dumps({
        "output": str(output),
        "case_count": report["suite"]["case_count"],
        "packages": report["packages"],
        "generic_basis": report["compilation"]["basis_gates"],
        "max_statevector_probability_abs_error": report["max_statevector_probability_abs_error"],
        "max_stateprep_alternative_probability_abs_error": report["max_stateprep_alternative_probability_abs_error"],
        "generic_basis_cx_existing": report["state_preparation_comparison"]["generic_basis_cx_existing_min_max"],
        "generic_basis_cx_alternative": report["state_preparation_comparison"]["generic_basis_cx_alternative_min_max"],
        "execution": report["execution"],
    }, indent=2))


if __name__ == "__main__":
    main()
