"""Propagate stencil quantization through the actual capillary and sharpening formulas.
This is a saved-state sensitivity audit, not a physical-model validation.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone35.arithmetic import Stencil
from milestone21.solver import derivatives,weights,dot,W7
from milestone18.transport import C7
O=Path(__file__).parent/'results';B=O.parent.parent/'milestone34/results/gate_1';d=np.load(B/'fields.npz');c=json.loads((B/'report.json').read_text())['configuration'];sigma=c['sigma'];xi=c['xi'];res=[]
def terms(a,rho,g,l):
    chem=48*sigma/xi*a*(a-1)*(a-.5)-1.5*sigma*xi*l
    mag=np.linalg.norm(g,axis=0);normal=np.divide(g,mag,out=np.zeros_like(g),where=mag>1e-10)
    return normal,chem*g/rho,weights(W7)*dot(C7,normal)*4*a*(1-a)/xi,mag>1e-10
for k in (24,32,40,48):
    q=Stencil(k);err=np.zeros(3);threshold=0
    for a,rho in zip(d['alpha'],d['rho']):
        g,l=q.compute(a);rg,rl=derivatives(a);v=terms(a,rho,g,l);r=terms(a,rho,rg,rl);threshold+=np.count_nonzero(v[3]!=r[3]);err=np.maximum(err,[abs(x-y).max() for x,y in zip(v[:3],r[:3])])
    res.append(dict(bits=k,all_snapshots=len(d['steps']),normal_threshold_disagreements=int(threshold),normal_maxabs=float(err[0]),capillary_acceleration_maxabs=float(err[1]),phase_sharpening_source_maxabs=float(err[2])))
    print(res[-1],flush=True)
(O/'force_audit.json').write_text(json.dumps(res,indent=2)+'\n')
