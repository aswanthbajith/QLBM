"""Full input, output, work, Clifford+T, depth-bound and bank-budget accounting."""

import argparse
from pathlib import Path
import numpy as np
from qiskit.circuit.library import CCXGate
from qlbm.multiphase import Physics, build, quantize, PhaseRegionMass
from qlbm.multiphase.evolution import resources
from milestone38.dam_break import initial_conditions, write_status


def audit(recycle_workspace=False):
    cfg = Physics(nu_liquid=2.682408846068862e-6, sigma=4.971410711330917e-6)
    values, offset, _ = initial_conditions((16, 16, 32), cfg)
    variants = {}
    for share in (False, True):
        t = build(
            values.shape[1:],
            cfg,
            48,
            offset,
            share_faces=share,
            recycle_workspace=recycle_workspace,
        )
        stage = t.resources()
        variants["shared_faces" if share else "directed_faces"] = stage
    r = t.bits(1)
    t.initialize(r, quantize(values, t.k))
    load = sum(int(x).bit_count() for x in r[: t.bank].ravel())
    splits = []
    decomp = dict(CCXGate().definition.count_ops())
    for storage, b in [("history", None), ("pebbled", None)] + [
        ("budgeted", b) for b in (13, 14, 16, 20, 32, 64)
    ]:
        e = resources(t, 1280, storage, banks=b)
        e.update(
            input_X=load,
            total_X_CNOT_Toffoli=e["X"] + e["CNOT"] + e["Toffoli"],
            T_and_Tdg=(decomp["t"] + decomp["tdg"]) * e["Toffoli"],
        )
        splits.append(e)
    region = PhaseRegionMass(
        t.shape, t.k, np.flatnonzero(t.positions[:, 2] >= t.shape[-1] // 2)
    )
    c = region.resources()
    row = splits[2]
    clean = dict(
        steps=1280,
        banks=13,
        time_oracle_calls=2 * row["one_step_applications"],
        logical_qubits=row["logical_qubits"] + region.extra,
        measured_bits=region.width,
        input_X=load,
        X=2 * row["X"],
        CNOT=2 * row["CNOT"] + c["CNOT"],
        Toffoli=2 * row["Toffoli"] + c["Toffoli"],
        depth_bound=2 * row["depth_bound"] + c["depth_bound"],
    )
    clean["T_and_Tdg"] = (decomp["t"] + decomp["tdg"]) * clean["Toffoli"]
    scale = []
    for shape in ((2, 2, 2), (4, 4, 4), (8, 8, 8), t.shape):
        _, background, _ = initial_conditions(shape, cfg)
        for precision in (32, 48):
            if shape == t.shape and precision == 48:
                stage = t.resources()
            else:
                tape = build(
                    shape,
                    cfg,
                    precision,
                    background,
                    share_faces=True,
                    recycle_workspace=recycle_workspace,
                )
                stage = tape.resources()
            scale.append(
                dict(
                    shape_zyx=shape,
                    fractional_bits=precision,
                    bank=stage["one_bank_qubits"],
                    work=stage["work_qubits"],
                    elementary=sum(
                        stage["per_step"][kind] for kind in ("X", "CNOT", "Toffoli")
                    ),
                    depth_bound=stage["per_step"]["depth_bound"],
                )
            )
    return dict(
        status="completed",
        recycle_workspace=recycle_workspace,
        architecture=variants,
        full_scale=splits,
        spatial_and_precision_scaling=scale,
        regional_mass_clean_oracle=clean,
        regional_adder=c,
        CCX_decomposition=decomp,
        excludes=[
            "hardware connectivity and fault tolerance",
            "general quantum state preparation",
            "state-dependent sampling costs for arbitrary observables",
        ],
        interpretation="Register size counts all sites. Depth is a logical upper bound. Budgeted full-size schedules are cost projections.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--recycle-workspace", action="store_true")
    a = p.parse_args()
    write_status(a.report, audit(a.recycle_workspace))
