"""Compare the reference and compact compiled gate histories at every timestep."""

import argparse
import json
from hashlib import sha256
from math import prod
from pathlib import Path

import numpy as np
from milestone38.dam_break import write_status

from qlbm.multiphase.network import unpack


def _phase_mass(bits, sites):
    """Sum signed phase words, masking unused bits in the final packed lane."""
    phase = bits[19:]
    tail = sites % 64
    if tail:
        counts = np.bitwise_count(phase[:, :, :-1]).sum(axis=(0, 2), dtype=np.int64)
        counts += np.bitwise_count(phase[:, :, -1] & np.uint64((1 << tail) - 1)).sum(
            axis=0, dtype=np.int64
        )
    else:
        counts = np.bitwise_count(phase).sum(axis=(0, 2), dtype=np.int64)
    return sum(int(c) << i for i, c in enumerate(counts[:-1])) - (
        int(counts[-1]) << (len(counts) - 1)
    )


def compare(reference_dir, compact_dir, reference_history=None):
    """Check packed population banks and bind each endpoint to both decoded archives."""
    dirs = [Path(reference_dir), Path(compact_dir)]
    reports = [json.loads((d / "report.json").read_text()) for d in dirs]
    for report, compact in zip(reports, (False, True), strict=True):
        if (
            report.get("status") != "completed"
            or report.get("numerical_pass") is not True
        ):
            raise ValueError("incomplete gate trajectory")
        if report["run_parameters"].get("compact_arithmetic", False) is not compact:
            raise ValueError("wrong compiler in gate comparison")
    settings = [
        {k: v for k, v in r["run_parameters"].items() if k != "compact_arithmetic"}
        for r in reports
    ]
    if settings[0] != settings[1] or reports[0]["config"] != reports[1]["config"]:
        raise ValueError("physical or run parameters differ")
    steps = settings[0]["steps"]
    shape = tuple(settings[0]["shape"])
    sites = prod(shape)
    width = reports[0]["resources"]["population_word_bits"]
    if any(
        r["completed_steps"] != steps
        or r["resources"]["population_word_bits"] != width
        or tuple(r["shape_zyx"]) != shape
        for r in reports
    ):
        raise ValueError("incompatible population banks")
    lanes = (sites + 63) // 64
    bank_bytes = 26 * width * lanes * 8
    paths = [
        Path(reference_history) if reference_history else dirs[0] / "history.u64",
        dirs[1] / "history.u64",
    ]
    if paths[0].samefile(paths[1]) or any(
        p.stat().st_size != bank_bytes * (steps + 1) for p in paths
    ):
        raise ValueError("gate journals must be distinct and complete")
    raw_sha = sha256()
    with paths[0].open("rb") as first, paths[1].open("rb") as second:
        for index in range(steps + 1):
            a, b = first.read(bank_bytes), second.read(bank_bytes)
            if len(a) != bank_bytes or a != b:
                raise ValueError(
                    f"unequal or truncated population bank at step {index}"
                )
            raw_sha.update(a)
            bits = np.frombuffer(a, dtype="<u8").reshape(26, width, lanes)
            mass = _phase_mass(bits, sites)
            if index == 0:
                initial_mass = mass
            elif mass != initial_mass:
                raise ValueError(f"phase mass differs at step {index}")
            if index in (0, steps):
                ticks = np.stack([unpack(row, sites) for row in bits]).reshape(
                    26, *shape
                )
                for directory in dirs:
                    with np.load(
                        directory / "fields.npz", allow_pickle=False
                    ) as archive:
                        np.testing.assert_array_equal(
                            ticks,
                            archive["initial_ticks" if index == 0 else "final_ticks"],
                        )
    return dict(
        status="passed",
        steps=steps,
        shape_zyx=list(shape),
        fractional_bits=settings[0]["bits"],
        word_width=width,
        packed_banks_compared=steps + 1,
        bytes_per_journal=bank_bytes * (steps + 1),
        evolved_population_words=steps * 26 * sites,
        initial_population_words=26 * sites,
        disagreed=0,
        phase_mass_initial_ticks=str(initial_mass),
        maximum_phase_mass_drift_ticks=0,
        raw_gate_journal_sha256=raw_sha.hexdigest(),
        method="Byte comparison of both complete packed gate journals, including padding. Both endpoint banks matched their decoded field archives.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("compact", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--reference-history", type=Path)
    args = parser.parse_args()
    write_status(args.report, {"status": "running"})
    try:
        record = compare(args.reference, args.compact, args.reference_history)
    except BaseException as exc:
        write_status(args.report, {"status": "failed", "reason": repr(exc)})
        raise
    write_status(args.report, record)
