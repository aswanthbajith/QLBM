"""Run the packaged two-phase dam-break example from a source checkout."""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))


def main():
    """Run the installed CLI after making the source tree importable."""
    from qlbm.multiphase.cli import main as run

    run()


if __name__ == "__main__":
    main()
