"""Execute corrected clean time oracles at the successive power-of-two horizons."""

import argparse
from pathlib import Path

from coherent_evolution.verify import gate_ladder
from milestone38.dam_break import write_status

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    dest = p.parse_args().report
    result = gate_ladder("donor", True)
    write_status(
        dest,
        dict(
            status="completed",
            compiler="compact signed products and shifts",
            phase_momentum="donor",
            horizons=result,
        ),
    )
