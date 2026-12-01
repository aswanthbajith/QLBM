"""Reproducible sweep for the classical local D2Q9 two-phase components."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import two_phase_model as model


ROOT = Path(__file__).resolve().parent
RATIOS = (1.0, 10.0, 100.0, 1000.0 / 1.2)
OMEGA_PAIRS = ((0.25, 0.40), (0.50, 0.75), (1.0, 1.0))
DRAG_VALUES = (0.0, 0.2, 0.65)
SEEDS = tuple(range(8))

MOMENT_MATRIX = np.vstack((np.ones(9), model.C[:, 0], model.C[:, 1]))
NULLSPACE_PROJECTOR = np.eye(9) - MOMENT_MATRIX.T @ np.linalg.solve(
    MOMENT_MATRIX @ MOMENT_MATRIX.T, MOMENT_MATRIX
)


def make_populations(ratio: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.indices((4, 4))
    density_shape = 0.8 + 0.025 * x + 0.015 * y
    rho = np.stack((ratio * density_shape, density_shape), axis=-1)
    velocity = rng.uniform(-0.035, 0.035, size=(4, 4, 2, 2))
    populations = np.empty((4, 4, 9, 2), dtype=np.float64)
    for phase in range(2):
        equilibrium = model.equilibrium(rho[..., phase], velocity[..., phase, :])
        perturbations = np.empty((4, 4, 9), dtype=np.float64)
        for cell_y in range(4):
            for cell_x in range(4):
                vector = NULLSPACE_PROJECTOR @ rng.normal(size=9)
                vector /= max(float(np.max(np.abs(vector))), 1e-15)
                perturbations[cell_y, cell_x] = (
                    0.004 * rho[cell_y, cell_x, phase] * vector
                )
        populations[..., phase] = equilibrium + perturbations
    if np.min(populations) <= 0.0:
        raise AssertionError("seeded D2Q9 initial populations must be strictly positive")
    return populations


def independent_moments(populations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rho = np.zeros((4, 4, 2), dtype=np.float64)
    momentum = np.zeros((4, 4, 2, 2), dtype=np.float64)
    for y in range(4):
        for x in range(4):
            for phase in range(2):
                for direction in range(9):
                    value = float(populations[y, x, direction, phase])
                    rho[y, x, phase] += value
                    momentum[y, x, phase, 0] += value * float(model.C[direction, 0])
                    momentum[y, x, phase, 1] += value * float(model.C[direction, 1])
    return rho, momentum


def run(output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output path: {output}")
    sources = []
    targets = []
    references = []
    ratios = []
    omegas = []
    drags = []
    seeds = []
    max_reference_error = 0.0
    max_phase_mass_error = 0.0
    max_mixture_momentum_error = 0.0
    max_drag_impulse_error = 0.0
    min_target = float("inf")
    case_index = 0

    for ratio in RATIOS:
        for omega in OMEGA_PAIRS:
            for drag in DRAG_VALUES:
                for seed in SEEDS:
                    source = make_populations(ratio, seed)
                    target = model.collide_local(source, omega=omega, drag=drag)
                    reference = model.scalar_reference(source, omega=omega, drag=drag)
                    np.testing.assert_allclose(target, reference, rtol=3e-13, atol=3e-13)
                    source_rho, source_j = independent_moments(source)
                    target_rho, target_j = independent_moments(target)
                    mass_error = float(np.max(np.abs(target_rho - source_rho)))
                    momentum_error = float(np.max(np.abs(target_j.sum(axis=-2) - source_j.sum(axis=-2))))

                    total_rho = source_rho.sum(axis=-1)
                    source_u = np.divide(
                        source_j, source_rho[..., :, None], out=np.zeros_like(source_j),
                        where=source_rho[..., :, None] > 0.0,
                    )
                    reduced_mass = np.divide(
                        source_rho[..., 0] * source_rho[..., 1], total_rho,
                        out=np.zeros_like(total_rho), where=total_rho > 0.0,
                    )
                    expected_impulse = drag * reduced_mass[..., None] * (
                        source_u[..., 1, :] - source_u[..., 0, :]
                    )
                    observed_impulse = target_j[..., 0, :] - source_j[..., 0, :]
                    impulse_error = float(np.max(np.abs(observed_impulse - expected_impulse)))

                    max_reference_error = max(
                        max_reference_error, float(np.max(np.abs(target - reference)))
                    )
                    max_phase_mass_error = max(max_phase_mass_error, mass_error)
                    max_mixture_momentum_error = max(max_mixture_momentum_error, momentum_error)
                    max_drag_impulse_error = max(max_drag_impulse_error, impulse_error)
                    min_target = min(min_target, float(np.min(target)))
                    sources.append(source)
                    targets.append(target)
                    references.append(reference)
                    ratios.append(ratio)
                    omegas.append(omega)
                    drags.append(drag)
                    seeds.append(seed)
                    case_index += 1

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "local_collision_cases.npz",
        source=np.stack(sources),
        target=np.stack(targets),
        scalar_reference=np.stack(references),
        density_ratio=np.asarray(ratios, dtype=np.float64),
        omega=np.asarray(omegas, dtype=np.float64),
        drag=np.asarray(drags, dtype=np.float64),
        seed=np.asarray(seeds, dtype=np.int64),
        reference_densities=np.array((1000.0, 1.2)),
    )

    alpha = np.full((4, 4), 0.35, dtype=np.float64)
    mu, tensor, gradient = model.free_energy_pressure_tensor(
        alpha, total_density=2.0, bulk_strength=0.1, gradient_strength=0.02
    )
    closure_smoke = {
        "uniform_alpha": 0.35,
        "chemical_potential_uniform_abs_error": float(np.max(np.abs(mu - mu[0, 0]))),
        "pressure_tensor_off_diagonal_max_abs": float(np.max(np.abs(tensor[..., 0, 1]))),
        "pressure_tensor_uniform_abs_error": float(np.max(np.abs(tensor - tensor[0, 0]))),
        "gradient_max_abs": float(np.max(np.abs(gradient))),
    }
    if max_reference_error > 3e-13 or max_phase_mass_error > 3e-12 or max_mixture_momentum_error > 3e-12:
        raise AssertionError("local D2Q9 validation exceeded tolerances")
    if max_drag_impulse_error > 3e-12 or min_target < 0.0:
        raise AssertionError("drag impulse or positivity validation failed")
    closure_errors = (
        closure_smoke["chemical_potential_uniform_abs_error"],
        closure_smoke["pressure_tensor_off_diagonal_max_abs"],
        closure_smoke["pressure_tensor_uniform_abs_error"],
        closure_smoke["gradient_max_abs"],
    )
    if not np.isfinite(closure_errors).all() or max(closure_errors) > 1e-14:
        raise AssertionError("uniform free-energy closure smoke check failed")

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Numerically validated local D2Q9 collision/drag components; free-energy closure primitive only",
        "execution": "Classical NumPy arrays and independent scalar reference; no streaming evolution, quantum circuit, noisy simulation, or physical QPU",
        "case_count": case_index,
        "density_ratios_liquid_to_gas": list(RATIOS),
        "omega_pairs": [list(pair) for pair in OMEGA_PAIRS],
        "drag_values": list(DRAG_VALUES),
        "random_seeds": list(SEEDS),
        "reference_densities": [1000.0, 1.2],
        "max_vector_vs_scalar_reference_abs_error": max_reference_error,
        "max_local_phase_mass_abs_error": max_phase_mass_error,
        "max_local_mixture_momentum_abs_error": max_mixture_momentum_error,
        "max_observed_vs_analytic_drag_impulse_abs_error": max_drag_impulse_error,
        "minimum_target_population": min_target,
        "viscosity_mapping": "nu_p = cs^2*(1/omega_p - 1/2), dt=dx=1; omega in (0,1] only",
        "drag_energy_law": "relative velocity is contracted by (1-drag); relative kinetic energy change is -0.5*reduced_mass*drag*(2-drag)*|u_l-u_g|^2",
        "free_energy_uniform_field_smoke": closure_smoke,
        "unimplemented_model_parts": [
            "spatial streaming and solid-wall boundary conditions",
            "discrete Cahn-Hilliard phase diffusion/advection solver",
            "capillary pressure-tensor forcing in a stable D2Q9 time step",
            "wetting/contact-angle boundary condition",
            "hydrostatic initialization and dam-break benchmark",
        ],
        "raw_arrays": "local_collision_cases.npz",
        "interpretation": "Validates only local classical collision/drag algebra and uniform closure behavior. It is not a two-phase dam-break simulation or a quantum hardware implementation.",
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Local D2Q9 two-phase collision-component validation\n\n"
        "`local_collision_cases.npz` preserves all 288 seeded sources, outputs, and independent scalar references. `validation.json` records conservation, positivity, viscosity, and drag checks. These are local classical collision components only; no spatial fluid evolution or hardware result is included.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new output directory; an existing path is never overwritten")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("two-phase-local-%Y%m%dT%H%M%SZ")
    output = args.out or ROOT / "increment_results" / "two_phase_model" / stamp
    report = run(output)
    print(json.dumps({
        "output": str(output),
        "case_count": report["case_count"],
        "max_vector_vs_scalar_reference_abs_error": report["max_vector_vs_scalar_reference_abs_error"],
        "max_local_phase_mass_abs_error": report["max_local_phase_mass_abs_error"],
        "max_local_mixture_momentum_abs_error": report["max_local_mixture_momentum_abs_error"],
        "max_observed_vs_analytic_drag_impulse_abs_error": report["max_observed_vs_analytic_drag_impulse_abs_error"],
        "minimum_target_population": report["minimum_target_population"],
    }, indent=2))


if __name__ == "__main__":
    main()
