"""Compare actual population orbits at the common prefix and full benchmark frames."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from milestone38.dam_break import write_status

from qlbm.multiphase.network import unpack


def prefix(history, compact):
    """Read a completed logical bank from an immutable prefix of the raw gate journal."""
    with np.load(compact, allow_pickle=False) as b:
        ticks = b["final_ticks"]
        step = int(b["steps"][-1])
    n = ticks[0].size
    bank = 26 * 51
    with np.load(history / "checkpoint.npz", allow_pickle=False) as z:
        if int(z["step"]) < step:
            raise ValueError("prefix has not committed")
    lanes = (n + 63) // 64
    raw = np.memmap(
        history / "history.u64",
        dtype="<u8",
        mode="r",
        offset=step * bank * lanes * 8,
        shape=(bank, lanes),
    )
    words = np.stack(
        [unpack(raw[i * 51 : (i + 1) * 51], n) for i in range(26)]
    ).reshape(ticks.shape)
    np.testing.assert_array_equal(words, ticks)
    return dict(
        status="passed",
        step=step,
        shape_zyx=list(ticks.shape[1:]),
        population_words=int(ticks.size),
        disagreed=0,
        sha256=sha256(words.tobytes()).hexdigest(),
    )


def trajectories(old, new):
    """Quantify physical differences produced by opting into the revised equations."""
    with np.load(old, allow_pickle=False) as a, np.load(new, allow_pickle=False) as b:
        np.testing.assert_array_equal(a["steps"], b["steps"])
        np.testing.assert_array_equal(a["initial_ticks"], b["initial_ticks"])
        ref = a["alpha"]
        candidate = b["alpha"]
        hist_new = b["history"][:, 1:4]
        hist_old = a["history"][:, 1:4]
        delta = candidate - ref
        rms = np.sqrt((delta**2).mean(axis=(1, 2, 3)))
        different = (candidate >= 0.5) != (ref >= 0.5)
        return dict(
            status="completed",
            snapshots=len(ref),
            maximum_frame_phase_rmse=float(rms.max()),
            final_phase_rmse=float(rms[-1]),
            maximum_cell_phase_difference=float(abs(delta).max()),
            maximum_velocity_component_difference=float(
                abs(b["velocity"] - a["velocity"]).max()
            ),
            maximum_pressure_difference=float(abs(b["pressure"] - a["pressure"]).max()),
            wet_cell_differences_over_saved_frames=int(np.count_nonzero(different)),
            final_geometry_old=hist_old[-1].astype(int).tolist(),
            final_geometry_new=hist_new[-1].astype(int).tolist(),
            changed_front_width_height_timesteps=(hist_old != hist_new)
            .sum(axis=0)
            .tolist(),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("prefix", "trajectory"))
    cli.add_argument("first", type=Path)
    cli.add_argument("second", type=Path)
    cli.add_argument("report", type=Path)
    a = cli.parse_args()
    write_status(
        a.report, (prefix if a.kind == "prefix" else trajectories)(a.first, a.second)
    )
