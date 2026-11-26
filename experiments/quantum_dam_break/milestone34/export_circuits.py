"""Export lossless portable X/CX/CCX gate schedules and verify structural validity."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone34.arithmetic import Equilibrium
OUT=Path(__file__).parent/'results'
def main():
    report={}
    for name,phase in [('D3Q19',False),('D3Q7',True)]:
        q=Equilibrium(40,phase);g=q.gates;t,a,b=g.T
        assert np.all((0<=t)&(t<q.nqubits)) and np.all((-1<=a)&(a<q.nqubits)) and np.all((-1<=b)&(b<q.nqubits))
        assert np.all((a==-1)|(a!=t)) and np.all((b==-1)|((b!=t)&(b!=a)&(a>=0)))
        # No gate ever targets the original input words except when temporarily
        # used by CDKM; exact inverse and unchanged input checked in audit.py.
        path=OUT/f'{name.lower()}_equilibrium_gates.npz'
        np.savez_compressed(path,gates=g,nqubits=q.nqubits,input_widths=q.input_widths,output_widths=q.output_widths,scale=q.scale)
        with np.load(path) as d:assert np.array_equal(d['gates'],g) and int(d['scale'])==q.scale
        report[name]=dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),resources=q.resources(),gate_tuple='target,control1,control2 (-1 = absent control)',scale=q.scale,structural_pass=True)
    (OUT/'circuit_manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
