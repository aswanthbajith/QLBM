"""Full-grid logical resources including explicit phase/population supply and readout."""

import argparse
from pathlib import Path
from qiskit.circuit.library import CCXGate

from .dam_break import initial_conditions, write_status
from .evolution import resources
from .solver import quantize
from .step import Physics, build


def audit():
    config = Physics(nu_liquid=2.682408846068862e-6, sigma=4.971410711330917e-6)
    fields, offset, _ = initial_conditions((16, 16, 32), config)
    t = build(fields.shape[1:], config, k=48, background_offset=offset)
    z = t.bits(1)
    t.initialize(z, quantize(fields, 48))
    preparation = sum(int(word).bit_count() for word in z[: t.bank].ravel())
    base = t.resources()
    ccx = dict(CCXGate().definition.count_ops())
    if set(ccx) != {"h", "cx", "t", "tdg"}:
        raise ValueError(f"unexpected native CCX decomposition: {ccx}")
    estimates = {}
    for mode in ("history", "pebbled"):
        cost = resources(t, 1280, mode)
        count = cost["Toffoli"]
        maps = dict(
            X=preparation + cost["X"],
            CX=cost["CNOT"] + count * ccx["cx"],
            H=count * ccx["h"],
            T=count * ccx["t"],
            T_dagger=count * ccx["tdg"],
        )
        estimates[mode] = dict(
            evolution=cost,
            preparation_X=preparation,
            final_measurements=cost["final_readout_bits"],
            clifford_T_gates_including_preparation=maps,
            T_and_T_dagger=maps["T"] + maps["T_dagger"],
        )
    stage = {
        label: sum(v.get(k, 0) for k in ("X", "CNOT", "Toffoli"))
        for label, v in base["per_step_by_stage"].items()
    }
    return dict(
        shape_zyx=t.shape,
        one_bank_qubits=base["one_bank_qubits"],
        one_step=base,
        native_CCX_decomposition=ccx,
        stage_gate_counts=stage,
        full_trajectory=estimates,
        boundary="known classical initial words; all spatial field wires and geometry CNOTs counted; all final population bits read once",
        excludes=[
            "offline classical initialization and validation",
            "hardware routing and error correction",
            "state preparation of a general amplitude distribution",
            "statistical sampling of non-basis states",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    write_status(args.report, audit())
