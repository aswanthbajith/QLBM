"""Compile both face choices and measure logical work, preparation and bank tradeoffs."""

import argparse
from pathlib import Path

from milestone38.dam_break import initial_conditions, write_status
from qiskit.circuit.library import CCXGate

from qlbm.multiphase import PhasePlaneFlux, Physics, build, quantize
from qlbm.multiphase.evolution import resources


def audit():
    cfg = Physics(nu_liquid=2.682408846068862e-6, sigma=4.971410711330917e-6)
    shape = (16, 16, 32)
    data, offset, _ = initial_conditions(shape, cfg)
    out = {}
    splits = {}
    for name, compact in (
        ("baseline", False),
        ("centered", False),
        ("donor", False),
        ("donor", True),
    ):
        t = build(
            shape,
            cfg,
            48,
            offset,
            share_faces=True,
            recycle_workspace=True,
            phase_momentum=name,
            compact_arithmetic=compact,
        )
        key = name + "_compact" if compact else name
        r = t.resources()
        r["elementary"] = sum(r["per_step"][g] for g in ("X", "CNOT", "Toffoli"))
        out[key] = r
        if name == "donor":
            modes = [("history", None), ("budgeted", 64), ("budgeted", 13)]
            splits[key] = [
                resources(t, 1280, storage, banks=budget) for storage, budget in modes
            ]
    z = t.bits(1)
    t.initialize(z, quantize(data, 48))
    load = sum(int(x).bit_count() for x in z[: t.bank].flat)
    ccx = dict(CCXGate().definition.count_ops())
    plane = PhasePlaneFlux(shape, 48, "x", 11)
    return dict(
        shape_zyx=shape,
        fractional_bits=48,
        one_step=out,
        trajectory=splits,
        known_basis_preparation_X=load,
        full_readout=t.bank * t.n,
        flux_readout=plane.resources(),
        clifford_T_per_Toffoli=ccx,
        readout_scope="Digital basis output once; phase-flux-only clean oracle adds the observable and the inverse evolution.",
        excludes=[
            "hardware connectivity",
            "error correction",
            "arbitrary amplitude preparation",
            "sampling resources in superposition",
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    dest = p.parse_args().report
    write_status(dest, audit())
