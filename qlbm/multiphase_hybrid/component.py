"""QCFD-Lab component adapter for reversible D2Q9 periodic streaming."""
from __future__ import annotations

from logging import Logger

from qiskit import QuantumCircuit
from qlbm.components.base import QuantumComponent

from .qiskit_circuit import append_controlled_x
from .streaming import layout_for_shape, periodic_streaming_gates


class TwoPhasePeriodicStreamingOperator(QuantumComponent):
    """A QCFD-Lab QuantumComponent for signed two-distribution D2Q9 streaming.

    The circuit acts on the amplitude-encoded signed population layout for the
    selected power-of-two periodic grid. It contains streaming only; collision,
    forces, population preparation, decoding, and phase correction are handled
    by the classical/hybrid solver.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        logger: Logger | None = None,
    ) -> None:
        self.layout = layout_for_shape(shape)
        if logger is None:
            super().__init__()
        else:
            super().__init__(logger=logger)
        self.circuit = self.create_circuit()

    def __str__(self) -> str:
        return f"TwoPhasePeriodicStreamingOperator(shape={self.layout.shape})"

    def create_circuit(self) -> QuantumCircuit:
        circuit = QuantumCircuit(
            self.layout.n_qubits,
            name="two_phase_d2q9_periodic_stream",
        )
        for gate in periodic_streaming_gates(self.layout):
            append_controlled_x(circuit, gate)
        return circuit
