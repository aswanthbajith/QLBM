"""Tests for the explicit local two-phase solver run modes."""

# Test method names carry the test intent without duplicate docstrings.
# ruff: noqa: D101, D102

import importlib.util
import json
import unittest
from dataclasses import replace
from typing import cast

import numpy as np

from qlbm.multiphase.d2q9 import runner
from qlbm.multiphase.d2q9 import solver as lbm


def smooth_state(params: lbm.LBMParameters) -> lbm.LBMState:
    """Build a smooth, low-velocity state for short trajectory checks."""
    y, x = np.indices((4, 4), dtype=np.float64)
    angle_x = 2.0 * np.pi * x / 4.0
    angle_y = 2.0 * np.pi * y / 4.0
    phi = 0.2 + 0.02 * np.cos(angle_x) * np.sin(angle_y)
    velocity = np.empty((4, 4, 2), dtype=np.float64)
    velocity[..., 0] = 0.005 * np.sin(angle_x) * np.cos(angle_y)
    velocity[..., 1] = -0.005 * np.cos(angle_x) * np.sin(angle_y)
    return lbm.initialize(phi, velocity, pressure=0.0, params=params)


def mild_parameters() -> lbm.LBMParameters:
    """Return stable material parameters for the compact test grid."""
    return lbm.LBMParameters(
        rho_liquid=10.0,
        rho_gas=1.0,
        dynamic_viscosity_liquid=0.05,
        dynamic_viscosity_gas=0.07,
        mobility=0.01,
        phase_coupling=1.0,
        bulk_energy=0.02,
        gradient_energy=0.005,
    )


class TestTwoPhaseSolverRunner(unittest.TestCase):
    def test_classical_and_logical_trajectories_match_scalar_reference(self):
        params = mild_parameters()
        initial = smooth_state(params)

        classical = runner.run_solver(initial, params, steps=6, mode="classical")
        logical = runner.run_solver(initial, params, steps=6, mode="logical_exact")
        scalar = runner.run_independent_reference(initial, params, steps=6)

        self.assertEqual(classical.state.step, 6)
        self.assertEqual(logical.state.step, 6)
        self.assertEqual(scalar.state.step, 6)
        self.assertEqual(len(classical.diagnostics), 6)
        self.assertEqual(len(logical.diagnostics), 6)
        for result in (classical, logical):
            errors = runner.compare_states(result.state, scalar.state, params)
            self.assertLess(errors["flow_population_max_abs"], 2e-12)
            self.assertLess(errors["phase_population_max_abs"], 2e-12)
            self.assertLess(errors["order_parameter_max_abs"], 2e-12)
            self.assertLess(errors["velocity_max_abs"], 2e-12)

        logical_resources = logical.report["resources"]
        self.assertEqual(logical_resources["logical_qubits"], 10)
        self.assertEqual(logical_resources["statevector_dimension"], 1024)
        self.assertEqual(
            logical_resources["complex128_statevector_bytes_lower_bound"], 16384
        )
        self.assertEqual(
            logical_resources["logical_streaming_controlled_x_operations_per_step"],
            8,
        )
        self.assertEqual(logical_resources["physical_qpu_jobs"], 0)
        self.assertIsNone(logical_resources["backend_target"])
        self.assertIsNone(logical_resources["noise_model"])
        self.assertFalse(logical_resources["quantum_advantage_claimed"])
        self.assertFalse(logical.report["execution"]["physical_hardware_execution"])
        json.dumps(classical.report)
        json.dumps(logical.report)
        json.dumps(scalar.report)

    def test_zero_step_qiskit_mode_is_reported_as_no_execution(self):
        params = mild_parameters()
        result = runner.run_solver(
            smooth_state(params),
            params,
            steps=0,
            mode="qiskit_sampled",
            shots=1024,
        )
        self.assertEqual(result.state.step, 0)
        self.assertEqual(result.report["steps_completed"], 0)
        self.assertEqual(result.report["resources"]["total_shots"], 0)
        self.assertFalse(result.report["execution"]["measurement_feedback"])
        self.assertEqual(
            result.report["execution"]["statevector_simulation"],
            "not executed (zero steps)",
        )

    def test_flux_bounds_work_is_counted_as_classical_in_hybrid_report(self):
        params = replace(
            mild_parameters(), phase_bounds_policy="mass_conservative_flux"
        )
        initial = lbm.initialize(
            np.full((4, 4), 0.99), np.zeros((4, 4, 2)), params=params
        )
        phase = initial.phase.copy()
        phase[1, 1, 3] += 2.0
        phase[1, 1, 0] -= 2.0
        initial = lbm.LBMState(initial.flow, phase)

        result = runner.run_solver(initial, params, steps=1, mode="logical_exact")
        resources = result.report["resources"]
        execution = result.report["execution"]

        self.assertEqual(resources["phase_bounds_policy"], "mass_conservative_flux")
        self.assertEqual(resources["phase_bounds_correction_applied_steps"], 1)
        self.assertEqual(resources["classical_flux_reconstruction_fft_pairs"], 1)
        self.assertGreater(resources["classical_phase_bounds_bisection_iterations"], 0)
        self.assertIn(
            "classical global box target", execution["phase_bounds_correction"]
        )
        self.assertFalse(execution["physical_hardware_execution"])
        self.assertEqual(resources["physical_qpu_jobs"], 0)

    def test_invalid_run_inputs_are_rejected(self):
        params = mild_parameters()
        initial = smooth_state(params)
        for steps in (-1, 1.5, True):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                runner.run_solver(initial, params, steps=cast(int, steps))
        with self.assertRaises(ValueError):
            runner.run_solver(
                initial,
                params,
                steps=1,
                mode=cast(runner.ExecutionMode, "device"),
            )
        with self.assertRaises(ValueError):
            runner.run_solver(initial, params, steps=1, mode="classical", shots=10)
        with self.assertRaises(ValueError):
            runner.run_solver(
                initial, params, steps=1, mode="qiskit_sampled", shots=None
            )
        with self.assertRaises(ValueError):
            runner.run_solver(
                initial, params, steps=1, mode="qiskit_sampled", shots=10, seed=-1
            )
        with self.assertRaises(ValueError):
            runner.run_independent_reference(initial, params, steps=0, max_cells=15)
        with self.assertRaises(ValueError):
            runner.compare_states(initial, lbm.LBMState(initial.flow, initial.phase, 1))

    @unittest.skipUnless(
        importlib.util.find_spec("qiskit") is not None,
        "Qiskit optional dependency is not installed in this interpreter",
    )
    def test_qiskit_sampled_runner_reports_simulator_only_execution(self):
        params = mild_parameters()
        result = runner.run_solver(
            smooth_state(params),
            params,
            steps=1,
            mode="qiskit_sampled",
            shots=8192,
            seed=17,
        )
        execution = result.report["execution"]
        resources = result.report["resources"]
        self.assertTrue(execution["measurement_feedback"])
        self.assertFalse(execution["physical_hardware_execution"])
        self.assertEqual(resources["physical_qpu_jobs"], 0)
        self.assertIsNone(resources["backend_target"])
        self.assertIsNone(resources["noise_model"])
        self.assertEqual(resources["shots_per_step"], 8192)
        self.assertEqual(resources["total_shots"], 8192)
        self.assertEqual(resources["measurement_bits_per_shot"], 10)
        self.assertEqual(resources["total_measurement_bits"], 81920)
        self.assertEqual(result.report["steps_completed"], 1)
        self.assertEqual(len(result.report["sample_reports"]), 1)
        json.dumps(result.report)


if __name__ == "__main__":
    unittest.main()
