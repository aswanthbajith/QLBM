"""Independent sparse coherent-basis permutation simulation (not full statevector).
Uses Python integer basis labels and complex amplitudes, not bit-packed evaluator.
"""
from pathlib import Path
import sys,json,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone34.arithmetic import Equilibrium
OUT=Path(__file__).parent/'results'
def encode(values,widths,offset=0):
    z=0
    for x,w in zip(values,widths):z|=(int(x)&((1<<w)-1))<<offset;offset+=w
    return z

def apply(z,g):
    for t,a,b in g:
        if (a<0 or (z>>a)&1) and (b<0 or (z>>b)&1):z^=1<<t
    return z

def main():
    report={}
    for phase,name in [(False,'D3Q19'),(True,'D3Q7')]:
        c=Equilibrium(40,phase);S=c.S
        v=np.array([[0,0,0,0],[S,S//16,-S//20,1],[S//2,-1,1,-S//8],[S//4,-S//16,S//12,S//20]],np.int64)
        expected=c.reference(v);coef=np.array([1,2j,-3,1-1j],complex);coef/=np.linalg.norm(coef)
        initial={encode(a,c.input_widths):b for a,b in zip(v,coef)}
        gates=c.gates.tolist();actual={apply(z,gates):a for z,a in initial.items()}
        wanted={encode(vv,c.input_widths)|encode(ee,c.output_widths,c.inputs):a for vv,ee,a in zip(v,expected,coef)}
        assert actual==wanted
        back={apply(z,gates[::-1]):a for z,a in actual.items()};assert back==initial
        report[name]=dict(branches=len(actual),complex_amplitude_max_error=0.,norm_error=abs(sum(abs(a)**2 for a in actual.values())-1),exact_inverse=True,expected_basis_mapping=True,scope='Sparse four-branch coherent basis permutation of logical X/CX/CCX gates; no dense full statevector or hardware execution')
    (OUT/'sparse_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
