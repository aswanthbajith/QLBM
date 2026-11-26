from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone35.neighbor_read import NeighborRead
from milestone34.sparse_audit import encode,apply
O=Path(__file__).parent/'results';rng=np.random.default_rng(54);rows=[]
for shape in ((2,2,2),(2,2,4)):
 q=NeighborRead(shape,8);z,y,x,i=np.indices((*shape,19));a=np.stack((x,y,z,i),axis=-1).reshape(-1,4);bank=rng.integers(-128,128,(len(a),q.cells),dtype=np.int64);v=np.column_stack((a,bank));e=q.reference(v);assert np.array_equal(q.evaluate(v),e);sel=v[[0,len(v)//3,len(v)//2,-1]];amp=np.array([1,2j,-3,1-1j],complex);amp/=np.linalg.norm(amp);start={encode(a,q.input_widths):b for a,b in zip(sel,amp)};g=q.gates.tolist();actual={apply(z,g):a for z,a in start.items()};want={encode(a,q.input_widths)|encode(b,q.output_widths,q.inputs):c for a,b,c in zip(sel,q.reference(sel),amp)};assert actual==want;assert {apply(z,g[::-1]):a for z,a in actual.items()}==start
 rows.append(dict(shape=shape,word_bits=8,tested_inputs=len(v),exact_read=True,clean_workspace=True,complex_inverse=True,resources=q.resources(),scope='Input register bank read, not integrated into production trajectory'))
 print(rows[-1],flush=True)
(O/'read_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
