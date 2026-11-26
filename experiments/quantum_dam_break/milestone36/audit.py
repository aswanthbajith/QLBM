"""Saved-state gate comparisons and independent sparse complex basis test."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone36.arithmetic import InterfacePolynomial
from milestone35.arithmetic import Stencil
from milestone34.sparse_audit import encode,apply
from milestone21.solver import weights,dot,W7
from milestone18.transport import C7
O=Path(__file__).parent/'results';B=O.parent.parent/'milestone35/results/gate_1'
d=np.load(B/'fields.npz');cfg=json.loads((B/'report.json').read_text())['configuration'];xi=cfg['xi'];sigma=cfg['sigma'];st=Stencil(48);states=[]
for a,rho in zip(d['alpha'],d['rho']):
    grad,lap=st.compute(a);m=np.linalg.norm(grad,axis=0);normal=np.divide(grad,m,out=np.zeros_like(grad),where=m>1e-10);states.append((a,rho,grad,lap,normal))
results=[]
for k in (24,32,40,48):
    q=InterfacePolynomial(k,xi);S=q.S;errors=np.zeros(4);n=0
    for a,rho,g,l,normal in states:
        v=np.rint(np.stack((a,l)).reshape(2,-1).T*S).astype(np.int64);z=q.evaluate(v);assert np.array_equal(z,q.reference(v));n+=len(v)
        m=z[:,2].reshape(a.shape)*sigma/(q.den*S);s=z[:,0].reshape(a.shape)*4/(xi*S)
        mr=48*sigma/xi*a*(a-1)*(a-.5)-1.5*sigma*xi*l;sr=4*a*(1-a)/xi
        errors=np.maximum(errors,[abs(m-mr).max(),abs(s-sr).max(),abs((m-mr)*g/rho).max(),abs(weights(W7)*dot(C7,normal)*(s-sr)).max()])
    row=dict(bits=k,cells=n,exact_integer=True,chemical_maxabs=float(errors[0]),sharpening_maxabs=float(errors[1]),capillary_acceleration_maxabs=float(errors[2]),phase_source_maxabs=float(errors[3]),resources=q.resources());results.append(row);print(row,flush=True)
(O/'audit.json').write_text(json.dumps(results,indent=2)+'\n')
q=InterfacePolynomial(48,xi);S=q.S;v=np.array([[0,0],[S//4,S//8],[3*S//4,-S//8],[S,0]],np.int64);e=q.reference(v);amp=np.array([1,2j,-3,1-1j],complex);amp/=np.linalg.norm(amp);initial={encode(a,q.input_widths):b for a,b in zip(v,amp)};g=q.gates.tolist();actual={apply(z,g):a for z,a in initial.items()};wanted={encode(vv,q.input_widths)|encode(ee,q.output_widths,q.inputs):a for vv,ee,a in zip(v,e,amp)};assert actual==wanted;assert {apply(z,g[::-1]):a for z,a in actual.items()}==initial
(O/'sparse_audit.json').write_text(json.dumps(dict(branches=4,exact_inverse=True,expected_basis_mapping=True,complex_amplitude_max_error=0.),indent=2)+'\n');np.savez_compressed(O/'interface_polynomial_gates.npz',gates=q.gates,input_widths=q.input_widths,output_widths=q.output_widths,qubits=q.nqubits,scale=S,chemical_denominator=q.den,coefficients=q.coeff)
