"""Check the inherited Rayleigh--Taylor diagnostic after mass-current coupling."""

import argparse
from pathlib import Path

from coherent_evolution.stratification import case
from milestone38.dam_break import write_status


def compare():
    tests = []
    for ratio in (998 / 1.2, 3.0):
        for sign, gravity in ((1, 6.25e-5), (-1, 6.25e-5), (1, 0)):
            gates = ratio > 800 and sign == 1 and gravity > 0
            tests.append(
                case(ratio, sign, gravity, "planar", gates, phase_momentum="donor")
            )
    return dict(status="completed", cases=tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    path = parser.parse_args().report
    write_status(path, compare())
