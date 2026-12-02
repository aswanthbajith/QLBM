"""Compile the signed periodic streamer locally with the optional Qiskit SDK.

Run with the documented isolated SDK interpreter. The script never loads IBM
credentials, selects a backend, or submits a job; output costs use a generic
basis and omit topology/routing.
"""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm
import two_phase_quantum_streaming as transport
from two_phase_quantum_streaming_validation import initial_state


ROOT = Path(__file__).resolve().parent
BASIS_GATES = ("rz", "sx", "x", "cx")
OPTIMIZATION_LEVEL = 2
SEED_TRANSPILER = 17


def build_circuit(
    amplitudes: np.ndarray,
    gates: tuple[transport.ControlledX, ...] = (),
):
    """Prepare one known input state, then append explicit logical controls."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation, XGate

    amplitudes = np.asarray(amplitudes, dtype=np.complex128)
    if amplitudes.ndim != 1 or amplitudes.size == 0 or amplitudes.size & (amplitudes.size - 1):
        raise ValueError("amplitudes must be a nonempty power-of-two vector")
    n_qubits = amplitudes.size.bit_length() - 1
    circuit = QuantumCircuit(n_qubits)
    circuit.append(StatePreparation(amplitudes), range(n_qubits))
    if gates:
        # Preserve state-preparation and streaming blocks during generic synthesis.
        circuit.barrier()
    for gate in gates:
        control_state = sum(value << bit for bit, value in enumerate(gate.values))
        operation = XGate().control(
            len(gate.controls), ctrl_state=control_state, annotated=True
        )
        circuit.append(operation, [*gate.controls, gate.target])
    return circuit


def circuit_metrics(circuit) -> dict[str, object]:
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
            sum(count for name, count in operations.items() if name in ("cx", "cz", "swap"))
        ),
    }


def _direct_code_amplitudes(flow: np.ndarray, phase: np.ndarray, normalization: float) -> np.ndarray:
    """Encode the same population profile using direction codes 0 through 8."""
    amplitudes = np.zeros(1 << transport.N_QUBITS, dtype=np.complex128)
    for distribution, values in enumerate((flow, phase)):
        for y in range(4):
            for x in range(4):
                for direction in range(9):
                    value = float(values[y, x, direction])
                    if value == 0.0:
                        continue
                    sign = int(value < 0.0)
                    index = sign | (distribution << 1) | (direction << 2) | (x << 6) | (y << 8)
                    amplitudes[index] = np.sqrt(abs(value) / normalization)
    return amplitudes


def _expected_from_gates(amplitudes: np.ndarray, destination) -> np.ndarray:
    result = np.zeros_like(amplitudes)
    for index, value in enumerate(amplitudes):
        result[destination(index)] = value
    return result


def _measurement_probability_error(actual: np.ndarray, expected: np.ndarray) -> float:
    """Compare computational-basis readout distributions, ignoring phases."""
    actual = np.asarray(actual, dtype=np.complex128)
    expected = np.asarray(expected, dtype=np.complex128)
    return float(np.max(np.abs(np.abs(actual) ** 2 - np.abs(expected) ** 2)))


def compile_streaming(output: Path) -> dict[str, object]:
    """Compile both direction-code choices, verify the state, and save QPY."""
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    try:
        from qiskit import qpy, transpile
        from qiskit.quantum_info import Statevector
    except ImportError as error:
        raise RuntimeError(
            "use /home/aswa/.venvs/qlbm-quantum-20261201/bin/python for the optional SDK"
        ) from error

    state, params = initial_state()
    collided = lbm.collide(state, params)
    factorized_amplitudes, factorized_l1 = transport.encode_signed_populations(
        collided.flow, collided.phase
    )
    l1 = float(np.sum(np.abs(collided.flow)) + np.sum(np.abs(collided.phase)))
    if abs(l1 - factorized_l1) > 1e-14:
        raise AssertionError("population L1 normalization changed during encoding")
    direct_amplitudes = _direct_code_amplitudes(collided.flow, collided.phase, l1)

    factorized_gates = transport.periodic_streaming_gates()
    direct_gates = transport.direct_direction_code_gates()
    circuits = {
        "factorized_state_preparation": build_circuit(factorized_amplitudes),
        "factorized_preparation_plus_streaming": build_circuit(
            factorized_amplitudes, factorized_gates
        ),
        "direct_state_preparation": build_circuit(direct_amplitudes),
        "direct_preparation_plus_streaming": build_circuit(direct_amplitudes, direct_gates),
    }
    transpiled = {
        name: transpile(
            circuit,
            basis_gates=list(BASIS_GATES),
            optimization_level=OPTIMIZATION_LEVEL,
            seed_transpiler=SEED_TRANSPILER,
        )
        for name, circuit in circuits.items()
    }

    factorized_expected = transport.apply_streaming(factorized_amplitudes)
    direct_expected = _expected_from_gates(direct_amplitudes, transport.direct_code_basis_destination)
    expected_outputs = {
        "factorized_state_preparation": factorized_amplitudes,
        "factorized_preparation_plus_streaming": factorized_expected,
        "direct_state_preparation": direct_amplitudes,
        "direct_preparation_plus_streaming": direct_expected,
    }
    checks: dict[str, object] = {}
    probability_vectors: dict[str, np.ndarray] = {}
    for name, expected in expected_outputs.items():
        logical_state = Statevector.from_instruction(circuits[name]).data
        compiled_state = Statevector.from_instruction(transpiled[name]).data
        logical_probability_error = _measurement_probability_error(logical_state, expected)
        compiled_probability_error = _measurement_probability_error(compiled_state, expected)
        # State preparation and streaming are followed only by computational-
        # basis measurement. The X/MCX streaming map permutes basis labels, so
        # relative phases cannot affect the output count distribution.
        if logical_probability_error > 1e-9 or compiled_probability_error > 1e-8:
            raise AssertionError(f"Qiskit measurement-probability check failed for {name}")
        checks[name] = {
            "logical_max_abs_measurement_probability_error": logical_probability_error,
            "generic_basis_max_abs_measurement_probability_error": compiled_probability_error,
            "logical_metrics": circuit_metrics(circuits[name]),
            "generic_basis_metrics": circuit_metrics(transpiled[name]),
        }
        probability_vectors[name] = np.abs(compiled_state) ** 2

    generic_delta = {
        "factorized_streaming_gate_count_over_state_preparation": (
            checks["factorized_preparation_plus_streaming"]["generic_basis_metrics"]["gate_count"]
            - checks["factorized_state_preparation"]["generic_basis_metrics"]["gate_count"]
        ),
        "factorized_streaming_cx_count_over_state_preparation": (
            checks["factorized_preparation_plus_streaming"]["generic_basis_metrics"]["cx_count"]
            - checks["factorized_state_preparation"]["generic_basis_metrics"]["cx_count"]
        ),
        "direct_streaming_gate_count_over_state_preparation": (
            checks["direct_preparation_plus_streaming"]["generic_basis_metrics"]["gate_count"]
            - checks["direct_state_preparation"]["generic_basis_metrics"]["gate_count"]
        ),
        "direct_streaming_cx_count_over_state_preparation": (
            checks["direct_preparation_plus_streaming"]["generic_basis_metrics"]["cx_count"]
            - checks["direct_state_preparation"]["generic_basis_metrics"]["cx_count"]
        ),
    }

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Qiskit logical and generic-basis streaming measurement probabilities verified locally; no backend or QPU used",
        "execution": "Qiskit Statevector probabilities and generic-basis transpilation of known-state StatePreparation plus basis-permutation streaming; no backend target or QPU",
        "software": {
            "qiskit": importlib.metadata.version("qiskit"),
            "numpy": np.__version__,
        },
        "grid": [4, 4],
        "register_qubits": transport.N_QUBITS,
        "basis": list(BASIS_GATES),
        "optimization_level": OPTIMIZATION_LEVEL,
        "seed_transpiler": SEED_TRANSPILER,
        "backend_target": None,
        "coupling_map": None,
        "routing_performed": False,
        "state_preparation_compiled": True,
        "state_preparation_scope": "Qiskit StatePreparation for this classically known post-collision population field; not a general loading algorithm",
        "verification_scope": "computational-basis measurement probabilities; relative phases are not compared because the remaining streaming gates only permute basis states and are followed by measurement",
        "physical_qpu_job": None,
        "circuits": checks,
        "generic_basis_streaming_delta_from_separate_state_preparation": generic_delta,
        "logical_controlled_x_reduction_fraction": 1.0
        - len(factorized_gates) / len(direct_gates),
        "omitted_costs": [
            "collision and force evaluation",
            "measurement, readout error, and finite-shot feedback",
            "backend-native compilation, qubit layout, routing, and noise",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "logical.qpy").open("wb") as handle:
        qpy.dump(list(circuits.values()), handle)
    with (output / "generic_basis.qpy").open("wb") as handle:
        qpy.dump(list(transpiled.values()), handle)
    np.savez_compressed(
        output / "statevector_probabilities.npz",
        factorized=np.abs(factorized_expected) ** 2,
        direct_baseline=np.abs(direct_expected) ** 2,
        factorized_state_preparation_generic_basis=probability_vectors["factorized_state_preparation"],
        factorized_stream_generic_basis=probability_vectors["factorized_preparation_plus_streaming"],
        direct_state_preparation_generic_basis=probability_vectors["direct_state_preparation"],
        direct_stream_generic_basis=probability_vectors["direct_preparation_plus_streaming"],
    )
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# 4x4 signed D2Q9 periodic streaming: Qiskit generic-basis check\n\n"
        "This artifact compiles Qiskit's known-state `StatePreparation` for a classically known post-collision population field, followed by either of two 10-qubit basis-permutation streaming maps, to `rz`, `sx`, `x`, and `cx` using optimization level 2 and seed 17. It compares the factorized x/y direction code with a direct direction-index baseline and checks logical and compiled computational-basis probabilities. Relative phases are not part of this check because the streaming gates only permute basis labels and the output is measured in that basis. `validation.json` reports state-preparation and combined gate costs plus the difference between their separate transpilation counts. This known-state preparation is not a general loading method. No backend target, coupling map, routing, noise, credentials, or QPU job was used. Collision and finite-shot feedback remain classical or unimplemented.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("qiskit-two-phase-streaming-%Y%m%dT%H%M%SZ")
    output = ROOT / "increment_results" / "two_phase_qiskit_streaming" / stamp
    report = compile_streaming(output)
    print(json.dumps({
        "output": str(output),
        "software": report["software"],
        "circuits": report["circuits"],
        "logical_controlled_x_reduction_fraction": report["logical_controlled_x_reduction_fraction"],
        "backend_target": report["backend_target"],
        "physical_qpu_job": report["physical_qpu_job"],
    }, indent=2))


if __name__ == "__main__":
    main()
