"""Screen the interface flux choices with the same initial data and speed guard."""

import argparse
from pathlib import Path

import numpy as np
from milestone38.dam_break import geometry, initial_conditions, write_status

from qlbm.multiphase import Physics, quantize

from .reference import advance


def screen(scheme, steps=1280):
    cfg = Physics(nu_liquid=2.682408846068862e-06, sigma=4.971410711330917e-06)
    v, offset, host = initial_conditions((16, 16, 32), cfg)
    v = quantize(v, 48) / (1 << 48)
    mass = v[19:].sum()
    low, high, speed, hits, drift = 1.0, 0.0, 0.0, 0, 0.0
    first_over = None
    for n in range(1, steps + 1):
        v, limited = advance(v, cfg, offset, scheme)
        a = v[19:].sum(axis=0)
        u = host.decode(v[:19], v[19:])[5]
        maximum = float(np.linalg.norm(u, axis=0).max())
        if not np.isfinite(v).all() or not np.isfinite(maximum) or np.abs(v).max() >= 4:
            raise ArithmeticError(f"unrepresentable trajectory at step {n}")
        if maximum > 0.1 and first_over is None:
            first_over = n
        low, high = min(low, float(a.min())), max(high, float(a.max()))
        speed, hits = max(maximum, speed), hits + limited
        drift = max(drift, float(abs(a.sum() / mass - 1)))
    return dict(
        steps=steps,
        scheme=scheme,
        reference="binary64, independently evaluated conservative target",
        phase_range=[low, high],
        max_speed=speed,
        production_speed_limit=0.1,
        first_speed_guard_failure=first_over,
        within_production_speed_guard=first_over is None,
        relative_phase_drift=drift,
        limited_faces=hits,
        final_geometry=geometry(a),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    for mode in ("centered", "donor"):
        record = screen(mode)
        write_status(args.directory / ("float_" + mode + ".json"), record)
