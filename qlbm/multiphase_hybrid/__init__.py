"""Hybrid D2Q9 two-phase solver as an opt-in QLBM package extension.

The implementation lives beside the existing qlbm.multiphase package so it
does not replace the reversible D3Q19/D3Q7 approach.
"""
from importlib import import_module

from .model import (
    CS2,
    LBMParameters,
    LBMState,
    LBMDiagnostics,
    capillary_pressure_balance,
    chemical_potential,
    initialize,
    macros,
    phase_free_energy,
    step,
)
from .runner import (
    EXECUTION_MODES,
    compare_states,
    run_independent_reference,
    run_solver,
)
from .streaming import (
    GridLayout,
    decode_signed_probabilities,
    encode_signed_populations,
    layout_for_shape,
    periodic_streaming_gates,
)

_COMPONENT_EXPORTS = {"TwoPhasePeriodicStreamingOperator"}


def __getattr__(name: str):
    """Load optional QLBM circuit adapters only when requested."""
    if name not in _COMPONENT_EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(".component", __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "CS2",
    "LBMParameters",
    "LBMState",
    "LBMDiagnostics",
    "GridLayout",
    "EXECUTION_MODES",
    "initialize",
    "step",
    "macros",
    "chemical_potential",
    "phase_free_energy",
    "capillary_pressure_balance",
    "run_solver",
    "run_independent_reference",
    "compare_states",
    "layout_for_shape",
    "periodic_streaming_gates",
    "encode_signed_populations",
    "decode_signed_probabilities",
    "TwoPhasePeriodicStreamingOperator",
]
