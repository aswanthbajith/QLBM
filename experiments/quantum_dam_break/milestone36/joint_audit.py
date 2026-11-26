from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone36.joint import JointInterface
from milestone36.arithmetic import InterfacePolynomial
from milestone35.arithmetic import Stencil
from milestone23.solver import neighbors
from milestone34.sparse_audit import encode,apply
O=Path(__file__).parent/'results';B=O.parent.parent/'milestone35/results/gate_1';d=np.load(B/'fields.npz');c=json.loads((B/'report.json').read_text())['configuration'];sigma=c['sigma'];xi=c['xi'];q=JointInterface(48,xi);s=Stencil(48);p=InterfacePolynomial(48,xi);err=np.zeros(4);cells=0
for a in d['alpha']:
    v=np.rint(neighbors(a).reshape(19,-1).T*q.S).astype(np.int64);z=q.evaluate(v);assert np.array_equal(z,q.reference(v));cells+=len(v)
    g,l,m,k=q.compute(a,sigma);rg,rl=s.compute(a);rm,rk=p.compute(a,rl,sigma);err=np.maximum(err,[abs(x-y).max() for x,y in zip((g,l,m,k),(rg,rl,rm,rk))])
S=q.S;v=np.array([np.zeros(19,dtype=np.int64),np.full(19,S),np.arange(19)*S//19,np.arange(18,-1,-1)*S//19]);z=q.reference(v);amp=np.array([1,2j,-3,1-1j],complex);amp/=np.linalg.norm(amp);initial={encode(a,q.input_widths):b for a,b in zip(v,amp)};g=q.gates.tolist();actual={apply(z,g):a for z,a in initial.items()};wanted={encode(vv,q.input_widths)|encode(ee,q.output_widths,q.inputs):a for vv,ee,a in zip(v,z,amp)};assert actual==wanted;assert {apply(z,g[::-1]):a for z,a in actual.items()}==initial
result=dict(cells=cells,exact_integer=True,complex_sparse_inverse=True,gradient_maxabs=float(err[0]),laplacian_maxabs=float(err[1]),chemical_maxabs=float(err[2]),sharpening_maxabs=float(err[3]),resources=q.resources(),scope='Standalone fused arithmetic. No intermediate readout of stencil result. Host supplies neighbour samples; not integrated into M36 trajectory.')
(O/'joint_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));np.savez_compressed(O/'joint_stencil_polynomial_gates.npz',gates=q.gates,input_widths=q.input_widths,output_widths=q.output_widths,qubits=q.nqubits,scale=S,chemical_denominator=q.poly.den,coefficients=q.poly.coeff)
