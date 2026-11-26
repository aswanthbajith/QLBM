from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone36.norm_squared import GradientNormSquared
from milestone35.arithmetic import Stencil
from milestone23.solver import neighbors
from milestone34.sparse_audit import encode,apply
O=Path(__file__).parent/'results';B=O.parent.parent/'milestone35/results/gate_1';d=np.load(B/'fields.npz');q=GradientNormSquared();s=Stencil();count=0;err=0.;mismatch=0;smallest=np.inf;S=q.S
for a in d['alpha']:
    v=np.rint(neighbors(a).reshape(19,-1).T*S).astype(np.int64);G=s.evaluate(v,False)[:,:3];z=q.evaluate(G);assert np.array_equal(z,q.reference(G));n,mask=q.decode(z);g=G/(12*S);r=np.sum(g*g,axis=1);err=max(err,float(abs(n-r).max()));mismatch+=np.count_nonzero(mask!=(np.linalg.norm(g,axis=1)>1e-10));count+=len(v);smallest=min(smallest,float(np.min(abs(np.linalg.norm(g,axis=1)-1e-10))))
# Independently test exact threshold near its boundary and large signed values.
from math import isqrt
b=isqrt(q.cut);v=np.array([[0,0,0],[b,0,0],[b+1,0,0],[-b,0,0],[-b-1,0,0],[7*S,-7*S,7*S]],np.int64);z=q.evaluate(v);assert np.array_equal(z,q.reference(v));assert z[:,2].tolist()==[0,0,1,0,1,1]
amp=np.array([1,2j,-3,1-1j],complex);amp/=np.linalg.norm(amp);initial={encode(a,q.input_widths):b for a,b in zip(v[:4],amp)};g=q.gates.tolist();actual={apply(z,g):a for z,a in initial.items()};wanted={encode(vv,q.input_widths)|encode(ee,q.output_widths,q.inputs):a for vv,ee,a in zip(v,z,amp)};assert actual==wanted;assert {apply(z,g[::-1]):a for z,a in actual.items()}==initial
res=dict(cells=count,exact_integer=True,complex_sparse_inverse=True,threshold_disagreements=int(mismatch),norm_squared_maxabs=err,closest_cutoff_distance=smallest,integer_threshold=q.cut,resources=q.resources(),scope='Standalone norm-squared and exact threshold oracle; no square root or division, not used in M36 evolution.')
(O/'norm_audit.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2));np.savez_compressed(O/'norm_squared_gates.npz',gates=q.gates,input_widths=q.input_widths,output_widths=q.output_widths,qubits=q.nqubits,scale=S,integer_threshold=q.cut)
