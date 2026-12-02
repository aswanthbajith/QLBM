"""Finite-shot ideal Qiskit hybrid feedback run for signed D2Q9 populations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm
import two_phase_lbm_reference as lbm_reference
from two_phase_qiskit_hybrid import (
    QISKIT_LOGICAL_PROBABILITY_TOLERANCE,
    sampled_logical_step,
)
import two_phase_quantum_streaming as transport
from two_phase_quantum_streaming_validation import initial_state


ROOT = Path(__file__).resolve().parent
DEFAULT_SHOTS = 8192
DEFAULT_STEPS = 10
DEFAULT_SEED = 20261202


def run(
    output: Path,
    *,
    shots: int = DEFAULT_SHOTS,
    steps: int = DEFAULT_STEPS,
    seed: int = DEFAULT_SEED,
    grid_shape: tuple[int, int] = (4, 4),
) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    if shots <= 0 or steps <= 0:
        raise ValueError("shots and steps must be positive")

    layout = transport.layout_for_shape(grid_shape)
    initial_lbm_state, params = initial_state(layout.shape)
    sampled_state = initial_lbm_state
    classical_state = sampled_state
    reference_state = sampled_state
    counts_by_step: list[np.ndarray] = []
    step_reports: list[dict[str, object]] = []
    maximum_flow_error = 0.0
    maximum_phase_error = 0.0
    maximum_phi_error = 0.0
    maximum_velocity_error = 0.0
    maximum_reference_flow_error = 0.0
    maximum_reference_phase_error = 0.0
    maximum_ideal_probability_error = 0.0

    for step_index in range(steps):
        sampled = sampled_logical_step(
            sampled_state,
            params,
            shots=shots,
            seed=seed + step_index,
        )
        classical_state, classical_diagnostics = lbm.step(classical_state, params)
        reference_state, reference_diagnostics = lbm_reference.step(
            reference_state, params, max_cells=layout.nx * layout.ny
        )
        sampled_state = sampled.state
        counts_by_step.append(sampled.counts)
        maximum_ideal_probability_error = max(
            maximum_ideal_probability_error,
            float(
                sampled.report[
                    "ideal_qiskit_probability_max_abs_error_vs_logical_reference"
                ]
            ),
        )

        sampled_phi = np.sum(sampled_state.phase, axis=-1)
        classical_phi = np.sum(classical_state.phase, axis=-1)
        sampled_velocity = lbm.macros(sampled_state, params)[2]
        classical_velocity = lbm.macros(classical_state, params)[2]
        errors = {
            "flow_max_abs_vs_classical": float(
                np.max(np.abs(sampled_state.flow - classical_state.flow))
            ),
            "phase_max_abs_vs_classical": float(
                np.max(np.abs(sampled_state.phase - classical_state.phase))
            ),
            "phi_max_abs_vs_classical": float(
                np.max(np.abs(sampled_phi - classical_phi))
            ),
            "velocity_max_abs_vs_classical": float(
                np.max(np.abs(sampled_velocity - classical_velocity))
            ),
        }
        maximum_flow_error = max(maximum_flow_error, errors["flow_max_abs_vs_classical"])
        maximum_phase_error = max(maximum_phase_error, errors["phase_max_abs_vs_classical"])
        maximum_phi_error = max(maximum_phi_error, errors["phi_max_abs_vs_classical"])
        maximum_velocity_error = max(
            maximum_velocity_error, errors["velocity_max_abs_vs_classical"]
        )
        scalar_errors = {
            "flow_max_abs_vs_scalar_reference": float(
                np.max(np.abs(sampled_state.flow - reference_state.flow))
            ),
            "phase_max_abs_vs_scalar_reference": float(
                np.max(np.abs(sampled_state.phase - reference_state.phase))
            ),
            "classical_flow_max_abs_vs_scalar_reference": float(
                np.max(np.abs(classical_state.flow - reference_state.flow))
            ),
            "classical_phase_max_abs_vs_scalar_reference": float(
                np.max(np.abs(classical_state.phase - reference_state.phase))
            ),
        }
        maximum_reference_flow_error = max(
            maximum_reference_flow_error,
            scalar_errors["flow_max_abs_vs_scalar_reference"],
        )
        maximum_reference_phase_error = max(
            maximum_reference_phase_error,
            scalar_errors["phase_max_abs_vs_scalar_reference"],
        )
        if sampled.diagnostics.max_mach > params.max_mach:
            raise AssertionError("sampled hybrid timestep exceeded the configured Mach limit")
        if sampled.diagnostics.min_phi < -1.0 or sampled.diagnostics.max_phi > 1.0:
            raise AssertionError("sampled hybrid timestep left the declared phase-field interval")
        step_reports.append(
            {
                "step": step_index + 1,
                "errors_vs_independent_classical_timestep": errors,
                "errors_vs_scalar_reference": scalar_errors,
                "sampled_diagnostics": sampled.diagnostics.__dict__,
                "classical_diagnostics": classical_diagnostics.__dict__,
                "scalar_reference_diagnostics": reference_diagnostics.__dict__,
                "hybrid_step": sampled.report,
            }
        )

    if maximum_phi_error > 0.1:
        raise AssertionError(
            f"{steps}-step phase-field sampling error too large: {maximum_phi_error:.3e}"
        )
    if maximum_velocity_error > 0.05:
        raise AssertionError(
            f"10-step velocity sampling error too large: {maximum_velocity_error:.3e}"
        )

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            "one finite-shot ideal Qiskit Statevector hybrid timestep completed and stayed in declared phase/Mach domains"
            if steps == 1
            else "finite-shot ideal Qiskit Statevector feedback loop completed and stayed in declared phase/Mach domains"
        ),
        "execution": "classical BGK collision, known-state Qiskit StatePreparation, logical MCX streaming, Qiskit Statevector ideal sampling, classical signed decode and global-moment correction; no noise, backend, or QPU",
        "grid": [layout.ny, layout.nx],
        "steps": steps,
        "shots_per_step": shots,
        "seed_sequence": [seed + index for index in range(steps)],
        "system_qubits": layout.n_qubits,
        "measurement_bits_per_shot": layout.n_qubits,
        "maximum_ideal_qiskit_probability_error_vs_logical_reference": (
            maximum_ideal_probability_error
        ),
        "ideal_qiskit_probability_comparison_tolerance": (
            QISKIT_LOGICAL_PROBABILITY_TOLERANCE
        ),
        "classical_feedback": {
            "sampled_counts_decoded_into_returned_state_for_classical_feedback": True,
            "another_hybrid_step_followed_the_last_sample": steps > 1,
            "global_corrections": [
                "phase-distribution zeroth moment restored to its conserved pre-collision total",
                "flow-distribution zeroth moment restored to its pre-streaming total",
                "flow first moment restored to its post-collision global value, which periodic streaming preserves",
            ],
            "local_population_values_clipped_or_rescaled": False,
        },
        "maximum_errors_vs_classical_trajectory": {
            "flow_population_max_abs": maximum_flow_error,
            "phase_population_max_abs": maximum_phase_error,
            "order_parameter_max_abs": maximum_phi_error,
            "velocity_max_abs": maximum_velocity_error,
        },
        "maximum_errors_vs_scalar_reference": {
            "sampled_flow_population_max_abs": maximum_reference_flow_error,
            "sampled_phase_population_max_abs": maximum_reference_phase_error,
            "classical_flow_population_max_abs": max(
                step["errors_vs_scalar_reference"][
                    "classical_flow_max_abs_vs_scalar_reference"
                ]
                for step in step_reports
            ),
            "classical_phase_population_max_abs": max(
                step["errors_vs_scalar_reference"][
                    "classical_phase_max_abs_vs_scalar_reference"
                ]
                for step in step_reports
            ),
        },
        "independent_reference": {
            "implementation": "scalar Python-loop collision and pull-stream D2Q9 timestep",
            "same_discrete_model": True,
            "explicit_max_cells_override": layout.nx * layout.ny,
            "physics_validation": False,
        },
        "step_records": step_reports,
        "resource_limitations": [
            "each step uses classically calculated populations for known-state preparation",
            "Qiskit StatePreparation is a known-state demonstration, not a scalable state-loading method",
            "all system measurement bits are sampled in an ideal statevector simulator; no device readout error or gate noise is included",
            "finite-shot global-moment corrections are classical and do not restore local populations",
            "this is a small-grid feasibility experiment, not evidence of quantum advantage",
        ],
        "raw_arrays": f"finite_shot_feedback_{layout.ny}x{layout.nx}.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / f"finite_shot_feedback_{layout.ny}x{layout.nx}.npz",
        initial_flow=initial_lbm_state.flow,
        initial_phase=initial_lbm_state.phase,
        sampled_counts=np.stack(counts_by_step),
        sampled_final_flow=sampled_state.flow,
        sampled_final_phase=sampled_state.phase,
        classical_final_flow=classical_state.flow,
        classical_final_phase=classical_state.phase,
        sampled_final_phi=np.sum(sampled_state.phase, axis=-1),
        classical_final_phi=np.sum(classical_state.phase, axis=-1),
    )
    (output / "validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    step_noun = "step" if steps == 1 else "steps"
    (output / "README.md").write_text(
        f"# {layout.ny}x{layout.nx} finite-shot ideal Qiskit hybrid feedback\n\n"
        "This experiment runs classical BGK collision, known-state Qiskit preparation, "
        "logical signed-population streaming, ideal Qiskit Statevector sampling, and "
        f"classical feedback for {steps} {step_noun} on grid {layout.ny}x{layout.nx}. Sampled counts are fed to the next "
        "classical collision after uniform corrections restore global phase mass and "
        "flow moments; no local values are clipped. `validation.json` compares each "
        "sampled trajectory with vectorized and scalar classical LBM updates, and the compressed "
        "array file preserves all count vectors and the final fields. This is ideal "
        "simulator sampling only: no backend, noise model, QPU job, or quantum-advantage "
        "claim is involved.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", type=int, default=DEFAULT_SHOTS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--ny", type=int, default=4)
    parser.add_argument("--nx", type=int, default=4)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("qiskit-two-phase-hybrid-%Y%m%dT%H%M%SZ")
    output = ROOT / "increment_results" / "two_phase_qiskit_hybrid" / stamp
    report = run(
        output,
        shots=args.shots,
        steps=args.steps,
        seed=args.seed,
        grid_shape=(args.ny, args.nx),
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "shots_per_step": report["shots_per_step"],
                "steps": report["steps"],
                "maximum_errors_vs_classical_trajectory": report[
                    "maximum_errors_vs_classical_trajectory"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
