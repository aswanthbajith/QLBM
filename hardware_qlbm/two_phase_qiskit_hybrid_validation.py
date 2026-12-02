"""Finite-shot ideal Qiskit hybrid feedback run for the signed 4x4 D2Q9 state."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_lbm as lbm
from two_phase_qiskit_hybrid import sampled_logical_step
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
) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    if shots <= 0 or steps <= 0:
        raise ValueError("shots and steps must be positive")

    initial_lbm_state, params = initial_state()
    sampled_state = initial_lbm_state
    classical_state = sampled_state
    counts_by_step: list[np.ndarray] = []
    step_reports: list[dict[str, object]] = []
    maximum_flow_error = 0.0
    maximum_phase_error = 0.0
    maximum_phi_error = 0.0
    maximum_velocity_error = 0.0

    for step_index in range(steps):
        sampled = sampled_logical_step(
            sampled_state,
            params,
            shots=shots,
            seed=seed + step_index,
        )
        classical_state, classical_diagnostics = lbm.step(classical_state, params)
        sampled_state = sampled.state
        counts_by_step.append(sampled.counts)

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
        if sampled.diagnostics.max_mach > params.max_mach:
            raise AssertionError("sampled hybrid timestep exceeded the configured Mach limit")
        if sampled.diagnostics.min_phi < -1.0 or sampled.diagnostics.max_phi > 1.0:
            raise AssertionError("sampled hybrid timestep left the declared phase-field interval")
        step_reports.append(
            {
                "step": step_index + 1,
                "errors_vs_independent_classical_timestep": errors,
                "sampled_diagnostics": sampled.diagnostics.__dict__,
                "classical_diagnostics": classical_diagnostics.__dict__,
                "hybrid_step": sampled.report,
            }
        )

    if maximum_phi_error > 0.1:
        raise AssertionError(f"10-step phase-field sampling error too large: {maximum_phi_error:.3e}")
    if maximum_velocity_error > 0.05:
        raise AssertionError(
            f"10-step velocity sampling error too large: {maximum_velocity_error:.3e}"
        )

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "finite-shot ideal Qiskit Statevector feedback loop completed and stayed in declared phase/Mach domains",
        "execution": "classical BGK collision, known-state Qiskit StatePreparation, logical MCX streaming, Qiskit Statevector ideal sampling, classical signed decode and global-moment correction; no noise, backend, or QPU",
        "grid": [4, 4],
        "steps": steps,
        "shots_per_step": shots,
        "seed_sequence": [seed + index for index in range(steps)],
        "system_qubits": 10,
        "measurement_bits_per_shot": 10,
        "classical_feedback": {
            "finite_shot_counts_fed_into_next_timestep": True,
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
        "step_records": step_reports,
        "resource_limitations": [
            "each step uses classically calculated populations for known-state preparation",
            "the saved Qiskit generic-basis cost is for one known 4x4 post-collision state, not a scalable state-loading method",
            "all ten measurement bits are sampled in an ideal statevector simulator; no device readout error or gate noise is included",
            "finite-shot global-moment corrections are classical and do not restore local populations",
            "this is a 4x4 feasibility experiment, not evidence of quantum advantage",
        ],
        "raw_arrays": "finite_shot_feedback_4x4.npz",
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "finite_shot_feedback_4x4.npz",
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
    (output / "README.md").write_text(
        "# 4x4 finite-shot ideal Qiskit hybrid feedback\n\n"
        "This experiment runs classical BGK collision, known-state Qiskit preparation, "
        "logical signed-population streaming, ideal Qiskit Statevector sampling, and "
        "classical feedback for ten 4x4 steps. Sampled counts are fed to the next "
        "classical collision after uniform corrections restore global phase mass and "
        "flow moments; no local values are clipped. `validation.json` compares each "
        "sampled trajectory with the deterministic classical LBM, and the compressed "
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
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("qiskit-two-phase-hybrid-%Y%m%dT%H%M%SZ")
    output = ROOT / "increment_results" / "two_phase_qiskit_hybrid" / stamp
    report = run(output, shots=args.shots, steps=args.steps, seed=args.seed)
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
