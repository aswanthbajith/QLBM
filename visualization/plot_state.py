"""Plot the middle-z phase fraction from a CLI-generated NPZ archive."""

import argparse
from pathlib import Path

import numpy as np


def main(argv=None):
    """Render a phase-fraction slice from a saved simulation archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--z-layer", type=int)
    parser.add_argument("--output", type=Path, default=Path("phase_fraction.png"))
    args = parser.parse_args(argv)

    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise SystemExit("install the project visualization extra: pip install '.[viz]'") from error

    with np.load(args.archive) as data:
        phase = np.asarray(data["phase_fraction"], dtype=np.float64)
    if phase.ndim != 3 or not np.isfinite(phase).all():
        raise SystemExit("archive phase_fraction must be a finite (z, y, x) array")
    layer = phase.shape[0] // 2 if args.z_layer is None else args.z_layer
    if not 0 <= layer < phase.shape[0]:
        raise SystemExit("--z-layer is outside the saved domain")

    figure, axis = plt.subplots(figsize=(6, 4), constrained_layout=True)
    image = axis.imshow(phase[layer], origin="lower", vmin=0.0, vmax=1.0, cmap="Blues")
    axis.set(title=f"Phase fraction, z layer {layer}", xlabel="x lattice site", ylabel="y lattice site")
    figure.colorbar(image, ax=axis, label="liquid phase fraction (lattice units)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
