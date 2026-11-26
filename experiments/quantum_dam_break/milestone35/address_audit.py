"""Exhaustive full-grid address verification and independent sparse gate simulation."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone35.neighbor_address import NeighborAddress
from milestone34.sparse_audit import encode,apply
O=Path(__file__).parent/'results';r=[]
for shape in ((2,2,2),(4,4,8),(16,16,32)):
    q=NeighborAddress(shape);nz,ny,nx=shape;z,y,x,i=np.indices((nz,ny,nx,19));v=np.stack((x,y,z,i),axis=-1).reshape(-1,4);ref=q.reference(v);out=q.evaluate(v);assert np.array_equal(ref,out)
    ids=[0,len(v)//3,len(v)//2,len(v)-1];sel=v[ids];ref=q.reference(sel);amp=np.array([1,2j,-3,1-1j],complex);amp/=np.linalg.norm(amp);start={encode(a,q.input_widths):b for a,b in zip(sel,amp)};g=q.gates.tolist();actual={apply(z,g):a for z,a in start.items()};expected={encode(a,q.input_widths)|encode(b,q.output_widths,q.inputs):c for a,b,c in zip(sel,ref,amp)};assert actual==expected;assert {apply(z,g[::-1]):a for z,a in actual.items()}==start
    r.append(dict(shape=shape,tested_addresses=len(v),exact_address=True,clean_workspace=True,exact_inverse=True,sparse_complex_branches=len(actual),resources=q.resources(),scope='Address arithmetic only; no data oracle or integrated trajectory'))
    if shape==(16,16,32):np.savez_compressed(O/'neighbor_address_gates.npz',gates=q.gates,input_widths=q.input_widths,output_widths=q.output_widths,qubits=q.nqubits,shape=shape)
    print(r[-1],flush=True)
(O/'address_audit.json').write_text(json.dumps(r,indent=2)+'\n')
