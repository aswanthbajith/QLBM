"""Independent scalar coordinate clamp, integer oracle and conservation test."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone18.transport import C19
from milestone35.arithmetic import Stencil
O=Path(__file__).parent/'results';q=Stencil(48);S=q.S;rng=np.random.default_rng(99);rows=[]
for shape in ((1,1,1),(2,3,4),(7,6,5)):
    a=rng.integers(-S,S,shape,dtype=np.int64);g,l=q.compute(a/S);want=np.empty((4,*shape),np.int64);nz,ny,nx=shape
    for z,y,x in np.ndindex(shape):
        v=[0,0,0,-24*int(a[z,y,x])]
        for dx,dy,dz in C19[1:].tolist():
            m=2 if abs(dx)+abs(dy)+abs(dz)==1 else 1;val=int(a[min(nz-1,max(0,z+dz)),min(ny-1,max(0,y+dy)),min(nx-1,max(0,x+dx))]);v[0]+=m*dx*val;v[1]+=m*dy*val;v[2]+=m*dz*val;v[3]+=m*val
        want[:,z,y,x]=v
    assert np.array_equal(g,want[:3]/(12*S));assert np.array_equal(l,want[3]/(6*S));assert sum(map(int,want[3].ravel()))==0
    rows.append(dict(shape=shape,cells=a.size,exact_coordinate_clamp=True,zero_sum_laplacian_integer=True))
(O/'boundary_audit.json').write_text(json.dumps(rows,indent=2)+'\n');print(rows)
