"""Run the M36 physical model with reversible D3Q7 phase-source arithmetic."""
import argparse
from pathlib import Path
from milestone36.run import run
from milestone36.solver import PolynomialDamBreak
from .circuit import phase_source

class SourceDamBreak(PolynomialDamBreak):
    def phase_source(self,normal):
        return phase_source(normal,self.last_sharpening)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--max-steps',type=int)
    args=parser.parse_args()
    run('gate',max_steps=args.max_steps,solver_type=SourceDamBreak,
        output_root=Path(__file__).parent/'results')
