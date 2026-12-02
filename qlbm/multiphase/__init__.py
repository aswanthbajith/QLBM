"""Reusable signed-population two-phase QLBM and its QCFD-Lab circuit component."""

from importlib import import_module

_PUBLIC = {
    "Physics": "step",
    "build": "step",
    "evolve": "solver",
    "quantize": "solver",
    "CheckpointPlan": "checkpoints",
    "TwoPhasePopulationStep": "qcfd",
    "PopulationEvolution": "qcfd",
    "PhaseRegionMass": "observable",
    "PhasePlaneFlux": "observable",
}
__all__ = list(_PUBLIC)


def __getattr__(name):
    if name not in _PUBLIC:
        raise AttributeError(name)
    value = getattr(import_module("." + _PUBLIC[name], __name__), name)
    globals()[name] = value
    return value
