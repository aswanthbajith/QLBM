"""Reproducibly validate the logical signed two-distribution D2Q9 transport map."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm
import two_phase_lbm_reference as lbm_reference
import two_phase_quantum_streaming as transport


ROOT = Path(__file__).resolve().parent
SHOTS = 8192
SEED = 20261202


def initial_state(
    grid_shape: tuple[int, int] = (4, 4),
) -> tuple[lbm.LBMState, lbm.LBMParameters]:
    ny, nx = transport.layout_for_shape(grid_shape).shape
    y, x = np.indices((ny, nx), dtype=np.float64)
    angle_x = 2.0 * np.pi * x / nx
    angle_y = 2.0 * np.pi * y / ny
    phi = 0.2 + 0.02 * np.cos(angle_x) * np.sin(angle_y)
    velocity = np.empty((ny, nx, 2), dtype=np.float64)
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
    return lbm.initialize(phi, velocity, pressure=0.0, params=params), params


def validate_exact_hybrid_trajectory(
    initial: lbm.LBMState,
    params: lbm.LBMParameters,
    steps: int = 10,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    hybrid_state = initial
    reference_state = initial
    per_step: list[dict[str, float | int]] = []
    arrays: dict[str, np.ndarray] = {}
    max_flow_error = 0.0
    max_phase_error = 0.0
    max_diagnostic_error = 0.0
    for step_index in range(1, steps + 1):
        hybrid_state, hybrid_diagnostics = transport.logical_hybrid_step_exact(
            hybrid_state, params
        )
        reference_state, reference_diagnostics = lbm_reference.step(
            reference_state,
            params,
            max_cells=initial.flow.shape[0] * initial.flow.shape[1],
        )
        flow_error = float(np.max(np.abs(hybrid_state.flow - reference_state.flow)))
        phase_error = float(np.max(np.abs(hybrid_state.phase - reference_state.phase)))
        diagnostic_error = max(
            abs(
                hybrid_diagnostics.order_parameter_after
                - reference_diagnostics.order_parameter_after
            ),
            abs(
                hybrid_diagnostics.mixture_mass_after
                - reference_diagnostics.mixture_mass_after
            ),
            float(
                np.max(
                    np.abs(
                        np.asarray(hybrid_diagnostics.physical_momentum_after)
                        - np.asarray(reference_diagnostics.physical_momentum_after)
                    )
                )
            ),
            float(
                np.max(
                    np.abs(
                        np.asarray(hybrid_diagnostics.momentum_balance_residual)
                        - np.asarray(reference_diagnostics.momentum_balance_residual)
                    )
                )
            ),
        )
        if hybrid_state.step != reference_state.step:
            raise AssertionError("logical and scalar trajectories have different step indices")
        per_step.append(
            {
                "step": step_index,
                "flow_max_abs_error": flow_error,
                "phase_max_abs_error": phase_error,
                "diagnostic_max_abs_error": diagnostic_error,
            }
        )
        max_flow_error = max(max_flow_error, flow_error)
        max_phase_error = max(max_phase_error, phase_error)
        max_diagnostic_error = max(max_diagnostic_error, diagnostic_error)
        arrays[f"logical_flow_step_{step_index:02d}"] = hybrid_state.flow
        arrays[f"logical_phase_step_{step_index:02d}"] = hybrid_state.phase
        arrays[f"scalar_flow_step_{step_index:02d}"] = reference_state.flow
        arrays[f"scalar_phase_step_{step_index:02d}"] = reference_state.phase

    return (
        {
            "steps": steps,
            "max_flow_population_abs_error": max_flow_error,
            "max_phase_population_abs_error": max_phase_error,
            "max_diagnostic_abs_error": max_diagnostic_error,
            "per_step": per_step,
            "finite_shot_counts_fed_back_into_timestep": False,
            "execution": "exact NumPy logical-statevector streaming with classically computed collision; independent scalar-loop reference",
        },
        arrays,
    )


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    state, params = initial_state()
    permutation = transport.verify_streaming_permutation()
    population = transport.validate_population_streaming(
        state.flow, state.phase, shots=SHOTS, seed=SEED
    )
    hybrid, hybrid_diagnostics = transport.logical_hybrid_step_exact(state, params)
    classical, classical_diagnostics = lbm.step(state, params)
    reference, reference_diagnostics = lbm_reference.step(state, params)
    hybrid_errors = {
        "flow_vs_vectorized_classical_max_abs": float(
            np.max(np.abs(hybrid.flow - classical.flow))
        ),
        "phase_vs_vectorized_classical_max_abs": float(
            np.max(np.abs(hybrid.phase - classical.phase))
        ),
        "flow_vs_scalar_reference_max_abs": float(
            np.max(np.abs(hybrid.flow - reference.flow))
        ),
        "phase_vs_scalar_reference_max_abs": float(
            np.max(np.abs(hybrid.phase - reference.phase))
        ),
    }
    trajectory, trajectory_arrays = validate_exact_hybrid_trajectory(state, params)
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
    if max(hybrid_errors.values()) > 2e-13:
        raise AssertionError("ideal logical hybrid step disagrees with the classical references")
    if (
        trajectory["max_flow_population_abs_error"] > 2e-13
        or trajectory["max_phase_population_abs_error"] > 2e-13
        or trajectory["max_diagnostic_abs_error"] > 2e-12
    ):
        raise AssertionError("ten-step ideal logical hybrid trajectory disagrees with the scalar reference")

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
        hybrid_flow=hybrid.flow,
        hybrid_phase=hybrid.phase,
        vectorized_classical_flow=classical.flow,
        vectorized_classical_phase=classical.phase,
        scalar_reference_flow=reference.flow,
        scalar_reference_phase=reference.phase,
        l1_normalization=np.asarray(normalization),
        **trajectory_arrays,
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
        "ideal_logical_hybrid_timestep": {
            "stages": [
                "classical variable-density BGK collision and force evaluation",
                "direct ideal NumPy amplitude loading from signed post-collision populations",
                "10-qubit logical controlled-X periodic streaming permutation",
                "exact statevector probability readout and sign/L1 decoding",
            ],
            "step_index": hybrid.step,
            "max_abs_difference_to_vectorized_classical_step": {
                "flow": hybrid_errors["flow_vs_vectorized_classical_max_abs"],
                "phase": hybrid_errors["phase_vs_vectorized_classical_max_abs"],
            },
            "max_abs_difference_to_independent_scalar_step": {
                "flow": hybrid_errors["flow_vs_scalar_reference_max_abs"],
                "phase": hybrid_errors["phase_vs_scalar_reference_max_abs"],
            },
            "diagnostics": hybrid_diagnostics.__dict__,
            "vectorized_classical_diagnostics": classical_diagnostics.__dict__,
            "scalar_reference_diagnostics": reference_diagnostics.__dict__,
            "finite_shot_counts_fed_back_into_timestep": False,
            "qiskit_or_qpu_execution": False,
        },
        "ten_step_exact_logical_hybrid_trajectory": trajectory,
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
            "The NumPy solver computes both signed distributions, the collision target, and their L1 normalization classically.",
            "The measured probability must be multiplied by the externally known L1 normalization and its sign label to reconstruct each value.",
            "Collision, chemical potential, force evaluation, and population re-preparation between timesteps are not implemented as quantum operations.",
            "The 8192-shot counts are one deterministic-seed ideal multinomial sample, not a noisy simulator or hardware measurement.",
        ],
        "raw_arrays": "signed_streaming_4x4.npz",
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# 4x4 signed two-distribution D2Q9 logical streaming\n\n"
        "`validation.json` records an exhaustive logical permutation check over all 1024 labels, including inverse and four-step periodic return, plus an exact population-level comparison, one complete ideal logical hybrid step, and a ten-step exact logical hybrid trajectory cross-checked after every step against the independent scalar D2Q9 reference. A seeded ideal 8192-shot streaming sample is retained separately and is not fed back into that trajectory. The factorized direction-code map uses 8 logical controlled-X operations with at most 3 controls, versus 24 operations with at most 5 controls for the direct direction-index baseline; both are exhaustively checked. `signed_streaming_4x4.npz` preserves initial signed populations and statevectors, one-step outputs, sampled counts, and each ten-step logical/reference population pair. The trajectory uses exact NumPy logical statevector operations only: no Qiskit synthesis, backend topology, noise model, QPU job, or physical measurement is included. State preparation and re-preparation costs remain unmeasured; collision is classical.\n",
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
