"""Exact integer and floating point checks on all saved M33 fields (no new evolution)."""
from pathlib import Path
import sys,json,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone34.arithmetic import Equilibrium
from milestone21.solver import equilibrium,weights,dot,W7
from milestone18.transport import C7,C19
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone33/results/gate_1'
def main():
    d=np.load(BASE/'fields.npz');rows=[]
    for k in (24,32,40,48):
        q=Equilibrium(k);h=Equilibrium(k,True);S=q.S;errs={};res={};ts=time.monotonic()
        # All saved field snapshots for 40 bits; initial and final for precision sweep.
        for t in (range(len(d['steps'])) if k==40 else (0,len(d['steps'])-1)):
            p=3*d['pressure'][t]/d['rho'][t];a=d['alpha'][t];u=d['velocity'][t]
            for name,circuit,x,ref in [('D3Q19',q,p,equilibrium(p,u)),('D3Q7',h,a,weights(W7)*a*(1+4*dot(C7,u)))]:
                v=np.rint(np.concatenate((x[None],u)).reshape(4,-1).T*S).astype(np.int64);got=circuit.evaluate(v,verify=True);expected=circuit.reference(v);assert np.array_equal(got,expected);assert np.array_equal(got.sum(1),(8 if circuit.phase else 72)*v[:,0]);actual=(got.T/circuit.scale).reshape(ref.shape);err=float(abs(actual-ref).max());errs[name]=max(err,errs.get(name,0));res[name]=circuit.resources()
        rows.append(dict(bits=k,fields_per_lattice=21 if k==40 else 2,cells_per_field=int(np.prod(a.shape)),maxabs=errs,resources=res,exact_integer=True,elapsed_s=time.monotonic()-ts));print(rows[-1],flush=True)
    (OUT/'audit.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
