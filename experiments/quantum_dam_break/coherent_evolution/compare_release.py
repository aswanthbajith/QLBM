"""Compare a complete run to both archives and bit-compare every M38 product."""

import argparse
import json
from pathlib import Path
import numpy as np
from milestone38.compare_archive import compare, signature
from milestone38.dam_break import write_status


def verify(candidate, baseline, m30, m37):
    result = {}
    for name, path, mode in (
        ("classical_M30", m30, "reference"),
        ("hybrid_M37", m37, "gate"),
    ):
        result[name] = compare(candidate, path, mode)
        if not result[name]["numerical_pass"]:
            raise AssertionError(name)
    fields = {}
    with (
        np.load(candidate / "fields.npz", allow_pickle=False) as a,
        np.load(baseline / "fields.npz", allow_pickle=False) as b,
    ):
        if set(a.files) != set(b.files):
            raise ValueError("archive inventories differ")
        for name in a.files:
            left, right = a[name], b[name]
            if (
                left.shape != right.shape
                or left.dtype != right.dtype
                or left.tobytes() != right.tobytes()
            ):
                raise AssertionError(f"byte mismatch in {name}")
            fields[name] = dict(
                shape=list(left.shape), dtype=str(left.dtype), values=left.size
            )
    return dict(
        status="completed",
        M30_M37=result,
        bit_identical_M38_arrays=fields,
        sha256_candidate=signature(candidate / "fields.npz"),
        sha256_original=signature(baseline / "fields.npz"),
        trajectory=json.loads((candidate / "report.json").read_text())[
            "completed_steps"
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("candidate", "baseline", "m30", "m37", "report"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    write_status(a.report, dict(status="running"))
    try:
        x = verify(a.candidate, a.baseline, a.m30, a.m37)
    except BaseException as e:
        write_status(a.report, dict(status="failed", error=str(e)))
        raise
    write_status(a.report, x)
