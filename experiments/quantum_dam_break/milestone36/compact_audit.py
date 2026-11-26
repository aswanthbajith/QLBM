"""Exact equality on production fields and signed boundary values; not full replay."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone36.arithmetic import InterfacePolynomial
from milestone35.arithmetic import Stencil
from milestone34.resource_depth import depth
O=Path(__file__).parent/'results';d=np.load(O.parent.parent/'milestone35/results/gate_1/fields.npz');s=Stencil(48);q=InterfacePolynomial(48);c=InterfacePolynomial(48,compact=True);S=q.S;count=0
for a in d['alpha']:
    _,l=s.compute(a);v=np.rint(np.stack((a,l)).reshape(2,-1).T*S).astype(np.int64);assert np.array_equal(q.evaluate(v),c.evaluate(v));count+=len(v)
eps=int(np.ceil(1e-10*S));rng=np.random.default_rng(361);a=np.array([-eps,-1,0,1,S//4,S//2,3*S//4,S-1,S,S+1,S+eps]);l=np.array([-5*S,-1,0,1,5*S]);av,lv=np.meshgrid(a,l);v=np.column_stack((av.ravel(),lv.ravel()));v=np.vstack((v,np.column_stack((rng.integers(-eps,S+eps+1,1000),rng.integers(-5*S,5*S+1,1000)))));assert np.array_equal(q.evaluate(v),c.evaluate(v));assert np.array_equal(c.evaluate(v),c.reference(v));result=dict(exact_equal=True,production_cells=count,additional_cases=len(v),reference=dict(**q.resources(),logical_asap_depth=depth(q.gates,q.nqubits)),compact=dict(**c.resources(),logical_asap_depth=depth(c.gates,c.nqubits)),scope='Optional compact circuit only. Full run uses reference circuit. Logical depth excludes routing, state preparation and hardware decomposition.')
(O/'compact_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
