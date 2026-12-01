"""Exact streaming checks and logical resource comparison for the prototype."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

import collision_increment as c
import experiment as e
import walls_increment as w

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "increment_results" / "stream_optimized"


def logical_metrics(gates, system_qubits: int, work_ancillas: int = 0) -> dict[str, object]:
    """Count logical gates and ASAP depth, parallelizing only disjoint supports."""
    width = max(system_qubits + work_ancillas,
                max((max(g[1] + (g[0],)) + 1 for g in gates), default=0))
    last_layer = [0] * width
    histogram: dict[str, int] = {}
    for target, controls, _values, angle in gates:
        support = tuple(controls) + (target,)
        layer = max((last_layer[q] for q in support), default=0) + 1
        for q in support:
            last_layer[q] = layer
        kind = "X" if angle is None else "Ry"
        key = f"{kind}_controls_{len(controls)}"
        histogram[key] = histogram.get(key, 0) + 1
    return {
        "logical_gate_count": len(gates),
        "logical_depth_asap": max(last_layer, default=0),
        "depth_model": "gate-order ASAP scheduling; disjoint supports may share a layer",
        "logical_gate_histogram": histogram,
        "max_controls": max((len(g[1]) for g in gates), default=0),
        "system_qubits": system_qubits,
        "work_ancillas": work_ancillas,
        "circuit_width": width,
        "native_two_qubit_gates": None,
        "transpiled_depth": None,
        "routing_swaps": None,
    }


def _check_arbitrary_superposition(gates) -> float:
    rng = np.random.default_rng(20261201)
    system = rng.normal(size=512) + 1j * rng.normal(size=512)
    system /= np.linalg.norm(system)
    state = np.zeros(1 << 13, dtype=np.complex128)
    state[:512] = system
    for gate in gates:
        e.apply(state, gate)
    expected = np.zeros_like(state)
    expected[:512] = w.reference(system)
    return float(np.max(np.abs(state - expected)))


def run() -> dict[str, object]:
    d1 = e.periodic()
    specular2 = e.stream2_gates()
    legacy = w.legacy_bounce_gates()
    optimized = w.bounce_gates(ancilla_offset=9)

    # Exact basis checks for both streaming layouts; the full-link verifier also
    # checks all invalid codes and that every work qubit returns to zero.
    e.test_permutation(5, d1, e.reference1)
    e.test_permutation(9, specular2, e.ref2)
    e.test_permutation(9, legacy, w.reference)
    w.verify_bounceback_permutation()
    superposition_error = _check_arbitrary_superposition(optimized)

    f = e.initial2()
    post = e.collide2(f)
    source = e.flatten(f)
    target = e.flatten(post)
    prep = e.prep(e.encode(source, True))
    collision = c.dilation(source, target, 9, (1, 2, 3, 4), c.groups2())
    integrated = prep + collision + w.bounce_gates(ancilla_offset=13)
    state = e.init_state(17, integrated)
    probability = (np.abs(state.reshape(-1, 512)) ** 2).sum(axis=0)
    phase_masses = np.array([source[p::2].sum() for p in (0, 1)])
    decoded = e.unflatten(e.decode(probability, phase_masses, True))
    expected = e.unflatten(w.reference(target))
    integrated_error = float(np.max(np.abs(decoded - expected)))

    try:
        qiskit_available = importlib.util.find_spec("qiskit") is not None
        runtime_available = importlib.util.find_spec("qiskit_ibm_runtime") is not None
    except (ImportError, ValueError):
        qiskit_available = runtime_available = False
    account_config_present = any(
        path.is_file() for path in (
            Path.home() / ".qiskit" / "qiskit-ibm.json",
            Path.home() / ".qiskit" / "account.json",
            Path.home() / ".config" / "qiskit" / "qiskit-ibm.json",
        )
    )

    report: dict[str, object] = {
        "scope": "logical exact-permutation comparison; no physical-QPU claim",
        "status": "Locally verified",
        "basis_states_checked": {"D1Q3_periodic": 32, "D2Q9_specular": 512,
                                  "D2Q9_full_link_legacy": 512,
                                  "D2Q9_full_link_factored_with_invalid_codes": 512},
        "arbitrary_complex_superposition_max_abs_error": superposition_error,
        "integrated_one_step_max_population_abs_error": integrated_error,
        "streaming_comparison": {
            "D1Q3_periodic": logical_metrics(d1, 5, 0),
            "D2Q9_specular_axis_separable": logical_metrics(specular2, 9, 0),
            "D2Q9_full_link_legacy_transpositions": logical_metrics(legacy, 9, 0),
            "D2Q9_full_link_factored": logical_metrics(optimized, 9, 4),
        },
        "one_step_D2Q9_resource_accounting": {
            "state_preparation_gates": len(prep),
            "state_preparation_max_controls": max((len(g[1]) for g in prep), default=0),
            "collision_gates": len(collision),
            "collision_max_controls": max((len(g[1]) for g in collision), default=0),
            "streaming_gates": len(w.bounce_gates(ancilla_offset=13)),
            "system_qubits": 9,
            "collision_environment_qubits": 4,
            "streaming_work_qubits": 4,
            "total_qubits": 17,
            "measurement_qubits_if_all_registers_are_read": 17,
            "population_register_qubits": 9,
            "classical_dependencies": [
                "classical collision target and state-preparation angles",
                "classical phase-mass scales for physical population decoding",
            ],
        },
        "native_synthesis": {
            "status": "Blocked by an identified technical limitation" if not qiskit_available or not runtime_available else "Implemented but untested",
            "qiskit_installed": qiskit_available,
            "qiskit_ibm_runtime_installed": runtime_available,
            "local_account_config_present": account_config_present,
            "transpilation": "not run; local Qiskit packages unavailable" if not qiskit_available else "available but not run",
            "native_two_qubit_gates": None,
            "routing_swaps": None,
            "backend": None,
            "job_id": None,
        },
        "physical_interpretation": (
            "Exact streaming permutation and channel integration are verified locally. "
            "This does not validate the reduced binary-mixture dam-release model as physical water-air flow."
        ),
        "physical_model_status": "Not implemented",
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "streaming_optimization.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
