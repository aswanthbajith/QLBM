"""Opt-in production-grid replay with a connected gradient/normal/phase-source circuit."""
import argparse
from pathlib import Path

from milestone36.run import run
from milestone36.solver import PolynomialDamBreak
from milestone37.circuit import circuit

RESULTS = Path(__file__).parent/'results'


class ConnectedDamBreak(PolynomialDamBreak):
    def phase_source_from_field(self, alpha, gradient):
        return circuit(self.stencil_k).source(alpha, self.xi)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--output', type=Path, default=RESULTS)
    args = parser.parse_args()
    run('gate', max_steps=args.max_steps, solver_type=ConnectedDamBreak, output_root=args.output)
