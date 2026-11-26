"""Saved field audit, independent integer reference and sparse complex permutation."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone35.arithmetic import Stencil
from milestone21.solver import derivatives
from milestone23.solver import neighbors
from milestone34.sparse_audit import encode,apply
OUT=Path(__file__).parent/'results';ROOT=OUT.parent.parent

def main():
    d=np.load(ROOT/'milestone34/results/gate_1/fields.npz');r=[]
    for k in (24,32,40,48):
        s=Stencil(k);g=Stencil(k,False);S=s.S;err=np.zeros(3);threshold=0;n=0;max_spurious=0.
        for i in (range(len(d['steps'])) if k==48 else (0,len(d['steps'])-1)):
            a=d['alpha'][i];u=d['velocity'][i];v=np.rint(neighbors(a).reshape(19,-1).T*S).astype(np.int64);n+=len(v)*4
            z=s.evaluate(v);assert np.array_equal(z,s.reference(v));G=z[:,:3].T.reshape(3,*a.shape)/(12*S);L=z[:,3].reshape(a.shape)/(6*S);gr,lr=derivatives(a);err[:2]=np.maximum(err[:2],[abs(G-gr).max(),abs(L-lr).max()]);threshold+=np.count_nonzero((np.linalg.norm(G,axis=0)>1e-10)!=(np.linalg.norm(gr,axis=0)>1e-10))
            for field in u:
                v=np.rint(neighbors(field).reshape(19,-1).T*S).astype(np.int64);z=g.evaluate(v);assert np.array_equal(z,g.reference(v));G=z.T.reshape(3,*a.shape)/(12*S);err[2]=max(err[2],abs(G-derivatives(field)[0]).max())
        r.append(dict(bits=k,cell_field_evaluations=n,exact_integer=True,phase_gradient_maxabs=float(err[0]),phase_laplacian_maxabs=float(err[1]),velocity_gradient_maxabs=float(err[2]),normal_threshold_disagreements=int(threshold),joint_resources=s.resources(),gradient_resources=g.resources()))
        print(r[-1],flush=True)
    (OUT/'audit.json').write_text(json.dumps(r,indent=2)+'\n')
    sparse={}
    for lap in (True,False):
        s=Stencil(48,lap);rng=np.random.default_rng(44);v=rng.integers(-s.S,s.S,(4,19),dtype=np.int64);e=s.reference(v);amp=np.array([1,2j,-3,1-1j],complex);amp/=np.linalg.norm(amp);initial={encode(a,s.input_widths):b for a,b in zip(v,amp)};g=s.gates.tolist();actual={apply(z,g):a for z,a in initial.items()};wanted={encode(vv,s.input_widths)|encode(ee,s.output_widths,s.inputs):a for vv,ee,a in zip(v,e,amp)};assert actual==wanted;assert {apply(z,g[::-1]):a for z,a in actual.items()}==initial;sparse[str(lap)]=dict(branches=4,exact_inverse=True,expected_basis_mapping=True,complex_amplitude_max_error=0.,norm_error=float(abs(sum(abs(a)**2 for a in actual.values())-1)))
        np.savez_compressed(OUT/('gradient_laplacian_gates.npz' if lap else 'gradient_gates.npz'),gates=s.gates,input_widths=s.input_widths,output_widths=s.output_widths,qubits=s.nqubits,scale=s.S)
    (OUT/'sparse_audit.json').write_text(json.dumps(sparse,indent=2)+'\n')
if __name__=='__main__':main()
