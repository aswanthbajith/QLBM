from pathlib import Path
import argparse,json
import numpy as np
from .circuit import Product,circuit,phase_source
from milestone18.transport import C19,C7,W7

def audit(directory):
    q=Product(4)
    a,b=np.meshgrid(np.arange(-16,17),np.arange(-31,32))
    pos,neg=q.execute(a/16,b/16,True)
    ref=(a*b+8)//16
    assert np.array_equal(ref,pos) and np.array_equal(-ref,neg)
    base=np.load(directory/'fields.npz')
    interface=np.load(directory/'interface_fields.npz')
    assert np.array_equal(base['steps'],interface['steps'])
    phases=base['alpha']
    coefficients=interface['sharpening']
    largest=0.
    s=1<<48
    for a,k in zip(phases,coefficients):
        pad=np.pad(np.rint(a*s).astype(np.int64),1,mode='edge')
        grad=np.zeros((3,*a.shape),np.int64)
        for direction in C19[1:]:
            v=pad[tuple(slice(1+d,1+d+n) for d,n in zip(direction[::-1],a.shape))]
            grad+=direction[:,None,None,None]*v*(2 if np.count_nonzero(direction)==1 else 1)
        grad=grad/(12*s)
        mag=np.linalg.norm(grad,axis=0)
        normal=np.divide(grad,mag,out=np.zeros_like(grad),where=mag>1e-10)
        # Batch independent slices to bound bit-vector length and verifier memory.
        for j in range(a.shape[0]):
            n=normal[:,j]
            out=phase_source(n,k[j],True)
            ticks=np.rint(n*s).astype(np.int64).astype(object)
            kt=np.rint(k[j]*s).astype(np.int64).astype(object)
            expected=np.asarray((ticks*kt+s//2)//s,dtype=np.int64)
            assert np.array_equal(out[1::2]*(8*s),expected)
            assert np.array_equal(out[2::2],-out[1::2]) and np.all(out[0]==0)
            old=W7[:,None,None]*np.einsum('id,dyx->iyx',C7,n)*k[j]
            largest=max(largest,float(abs(old-out).max()))
    q=circuit()
    return dict(frames=len(phases),cells=phases.size,signed_products=3*phases.size,
                small_exhaustive_cases=ref.size,integer_disagreements=0,
                max_source_difference=largest,logical_qubits=q.size,logical_gates=len(q.gates),
                successful_cleanup=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    print(json.dumps(audit(parser.parse_args().directory),indent=2))
