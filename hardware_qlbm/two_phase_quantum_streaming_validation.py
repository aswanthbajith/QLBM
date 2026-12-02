"""Reproducibly validate the logical signed two-distribution D2Q9 transport map."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm
import two_phase_quantum_streaming as transport


ROOT = Path(__file__).resolve().parent
SHOTS = 8192
SEED = 20261202


def initial_state() -> lbm.LBMState:
    y, x = np.indices((4, 4), dtype=np.float64)
    angle_x = 2.0 * np.pi * x / 4.0
    angle_y = 2.0 * np.pi * y / 4.0
    phi = 0.2 + 0.02 * np.cos(angle_x) * np.sin(angle_y)
    velocity = np.empty((4, 4, 2), dtype=np.float64)
    velocity[..., 0] = 0.005 * np.sin(angle_x) * np.cos(angle_y)
    velocity[..., 1] = -0.005 * np.cos(angle_x) * np.sin(angle_y)
    params = lbm.LBMParameters(
        rho_liquid=10.0,
        rho_gas=1.0,
        dynamic_viscosity_liquid=0.05,
        dynamic_viscosity_gas=0.07,
        mobility=0.01,
        phase_coupling=1.0,
        bulk_energy=0.02,
        gradient_energy=0.005,
    )
    return lbm.initialize(phi, velocity, pressure=0.0, params=params)


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    state = initial_state()
    permutation = transport.verify_streaming_permutation()
    population = transport.validate_population_streaming(
        state.flow, state.phase, shots=SHOTS, seed=SEED
    )
    amplitudes, normalization = transport.encode_signed_populations(state.flow, state.phase)
    streamed_amplitudes = transport.apply_streaming(amplitudes)
    classical_flow, classical_phase = transport.classical_stream(state.flow, state.phase)
    sampled_counts = np.asarray(population["sampled_counts"], dtype=np.int64)

    if population["sampled_count_total"] != SHOTS:
        raise AssertionError("ideal count sample has the wrong total shot count")
    if not permutation["all_basis_destinations_unique"]:
        raise AssertionError("the logical streaming map is not a reversible permutation")
    if population["exact_decoded_vs_classical_max_abs_error"] > 2e-14:
        raise AssertionError("logical signed streaming disagrees with classical transport")

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "signed_streaming_4x4.npz",
        flow_initial=state.flow,
        phase_initial=state.phase,
        amplitudes_initial=amplitudes,
        amplitudes_streamed=streamed_amplitudes,
        flow_classical_streamed=classical_flow,
        phase_classical_streamed=classical_phase,
        ideal_probabilities=np.abs(streamed_amplitudes) ** 2,
        sampled_counts=sampled_counts,
        l1_normalization=np.asarray(normalization),
    )
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Logical periodic streaming and ideal signed-population encoding verified; circuit synthesis and hardware execution remain unmeasured",
        "execution": population["execution"],
        "grid": [4, 4],
        "distribution_labels": ["flow pressure distribution", "phase order-parameter distribution"],
        "direction_code_map_in_solver_order": list(transport.DIRECTION_CODES),
        "qubit_layout_little_endian": {
            "q0": "population sign (0 positive, 1 negative)",
            "q1": "distribution (0 flow, 1 phase)",
            "q2_q3": "x direction code (0 stay, 1 negative, 2 positive, 3 padded)",
            "q4_q5": "y direction code (0 stay, 1 negative, 2 positive, 3 padded)",
            "q6_q7": "x cell address",
            "q8_q9": "y cell address",
        },
        "permutation_validation": permutation,
        "population_validation": {
            key: value for key, value in population.items() if key != "sampled_counts"
        },
        "logical_resource_boundary": {
            "system_qubits": permutation["qubits"],
            "valid_signed_population_labels": permutation["valid_population_label_states"],
            "padded_labels": permutation["padded_direction_label_states"],
            "controlled_x_operations": permutation["logical_controlled_x_count"],
            "maximum_controls_per_operation": permutation["max_logical_controls"],
            "logical_work_ancillas": permutation["work_ancillas"],
            "state_preparation_gates": None,
            "collision_gates": None,
            "measurement_readout_cost": None,
            "backend_native_cost_or_routing": None,
            "physical_qpu_job": None,
        },
        "hybrid_boundary": [
            "The NumPy solver computes both signed distributions and their L1 normalization classically.",
            "The measured probability must be multiplied by the externally known L1 normalization and its sign label to reconstruct each value.",
            "Collision, chemical potential, force evaluation, and population re-preparation between timesteps are not implemented as quantum operations.",
            "The 8192-shot counts are one deterministic-seed ideal multinomial sample, not a noisy simulator or hardware measurement.",
        ],
        "raw_arrays": "signed_streaming_4x4.npz",
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# 4x4 signed two-distribution D2Q9 logical streaming\n\n"
        "`validation.json` records an exhaustive logical permutation check over all 1024 labels, including inverse and four-step periodic return, plus an exact population-level comparison and a seeded ideal 8192-shot sample. The factorized direction-code map uses 8 logical controlled-X operations with at most 3 controls, versus 24 operations with at most 5 controls for the direct direction-index baseline; both are exhaustively checked. `signed_streaming_4x4.npz` preserves the signed source populations, encoded statevector, streamed statevector, classical output, ideal probabilities, and sampled counts. These are logical gates only: no Qiskit synthesis, backend topology, noise model, QPU job, or physical measurement is included. State preparation, collision, and re-preparation costs remain unmeasured.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("two-phase-signed-4x4-%Y%m%dT%H%M%SZ")
    output = ROOT / "increment_results" / "two_phase_quantum_streaming" / stamp
    report = run(output)
    print(json.dumps({
        "output": str(output),
        "permutation_validation": report["permutation_validation"],
        "population_validation": report["population_validation"],
        "logical_resource_boundary": report["logical_resource_boundary"],
    }, indent=2))


if __name__ == "__main__":
    main()
