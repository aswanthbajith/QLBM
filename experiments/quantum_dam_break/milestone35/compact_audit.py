"""Optional narrower gradient output registers. Exact equivalence, not default replay."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone35.arithmetic import Stencil
from milestone23.solver import neighbors
O=Path(__file__).parent/'results';d=np.load(O.parent.parent/'milestone34/results/gate_1/fields.npz');r={};rng=np.random.default_rng(101)
for lap in (True,False):
    a=Stencil(48,lap);b=Stencil(48,lap,compact=True);S=a.S;count=0
    for i in range(len(d['steps'])):
        fields=[d['alpha'][i]] if lap else d['velocity'][i]
        for field in fields:
            v=np.rint(neighbors(field).reshape(19,-1).T*S).astype(np.int64);assert np.array_equal(a.evaluate(v,verify=False),b.evaluate(v));count+=len(v)
    v=rng.integers(-2*S,2*S,(512,19),dtype=np.int64);v=np.vstack([v,np.full(19,-2*S),np.full(19,2*S-1)]);assert np.array_equal(a.evaluate(v),b.evaluate(v));count+=len(v)
    r[str(lap)]=dict(exact_equal=True,cell_field_evaluations=count,reference=a.resources(),compact=b.resources(),scope='Optional narrower output widths, not used in full simulation')
(O/'compact_audit.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
