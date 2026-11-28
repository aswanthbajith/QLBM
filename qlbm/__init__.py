"""Circuits, utilitites, and benchmarks for Quantum Lattice Boltzmann Methods.

The full internal documentation is available at https://qcfd-lab.github.io/qlbm/code/index.html#internal-docs.
"""

from importlib.util import find_spec

# Preserve upstream initialization order when its quantum stack is installed.
# The shared integer kernels are also used by the minimal historical CPU suite.
if find_spec("qiskit") is not None:
    from .components import (
        CQLBM,
        BounceBackReflectionOperator,
        MSStreamingOperator,
        SpecularReflectionOperator,
    )
    from .infra import AmplitudeResult, CircuitCompiler, QiskitRunner
    from .lattice import ABLattice, Lattice, LQLGALattice, MSLattice, SpaceTimeLattice

__all__ = [
    "ABLattice",
    "LQLGALattice",
    "Lattice",
    "MSLattice",
    "SpaceTimeLattice",
    "MSStreamingOperator",
    "SpecularReflectionOperator",
    "BounceBackReflectionOperator",
    "CQLBM",
    "CircuitCompiler",
    "QiskitRunner",
    "AmplitudeResult",
]
