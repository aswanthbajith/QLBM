"""Resource-width optimization; exact equality to the reference gate circuit.
No change to the default full-trajectory replay backend.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone34.arithmetic import Equilibrium
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone33/results/gate_1'
def main():
    d=np.load(BASE/'fields.npz');report={}
    for phase,name in [(False,'D3Q19'),(True,'D3Q7')]:
        q=Equilibrium(40,phase);c=Equilibrium(40,phase,compact=True);S=q.S;count=0
        # Domain edges: all combinations of near-boundary velocities and tiny signed ticks.
        from itertools import product
        pvalues=[-1,0,1,S-1,S,S+1] if phase else [-2*S+1,-S,-1,0,1,S,2*S-1]
        uvalues=[-S//4+1,-1,0,1,S//4-1]
        v=np.asarray(list(product(pvalues,uvalues,uvalues,uvalues)),np.int64)
        assert np.array_equal(q.evaluate(v),c.evaluate(v));count+=len(v)
        for t in range(len(d['steps'])):
            p=d['alpha'][t] if phase else 3*d['pressure'][t]/d['rho'][t];u=d['velocity'][t]
            v=np.rint(np.concatenate((p[None],u)).reshape(4,-1).T*S).astype(np.int64)
            assert np.array_equal(q.evaluate(v,verify=False),c.evaluate(v,verify=True));count+=len(v)
        old,new=q.resources(),c.resources();report[name]=dict(tested_cells=count,exact_equal=True,reference=old,compact=new,gate_reduction_percent=100*(1-new['gates']/old['gates']),qubit_reduction_percent=100*(1-new['qubits']/old['qubits']));print(name,report[name],flush=True)
    (OUT/'compact_audit.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
