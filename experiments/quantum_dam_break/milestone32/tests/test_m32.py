import numpy as np
import pytest
from milestone32.arithmetic import Force
from milestone32.solver import ForceDamBreak
from milestone31.solver import DerivedDamBreak
from milestone27.solver import ThreeDDamBreak
from milestone30.run import config
from milestone21.solver import C19, W19, CS2, hydrostatic

@pytest.mark.parametrize('k',[16,24,32,40,48])
def test_signed_exact_and_moments(k):
    rng=np.random.default_rng(32);S=1<<k
    for g in (6.25e-5,0.,-6.25e-5,None):
        q=Force(k,g);n=len(q.input_widths);v=rng.integers(-S+1,S,(257,n));v[0]=0;v[1]=1;v[2]=-1;v[3]=S-1;v[4]=-S+1
        o=q.evaluate(v);assert np.array_equal(o,q.reference(v))
        if g is None:
            assert np.all(o[:,6:].sum(1)==0)
            assert np.array_equal(o[:,6:]@C19,12*o[:,:3])
        else:assert np.all(o[:,2]==v[:,5]-round(g*S))
        assert np.array_equal(o[:,3:6],2*v[:,:3]+o[:,:3])

def test_reject_out_of_range():
    q=Force(24,None);v=np.zeros((1,9),np.int64);v[0,4]=q.S
    with pytest.raises(ValueError):q.evaluate(v)

def test_sparse_complex_inverse():
    q=Force(24,None);S=q.S;rng=np.random.default_rng(87);v=rng.integers(-S//8,S//8,(3,9));o=q.evaluate(v)
    def pack(row,widths,offset=0):
        z=0
        for val,w in zip(row,widths):z|=(int(val)&((1<<w)-1))<<offset;offset+=w
        return z
    def apply(z,gates):
        for t,a,b in gates:
            if (a<0 or (z>>int(a))&1) and (b<0 or (z>>int(b))&1):z^=1<<int(t)
        return z
    state={pack(row,q.input_widths):amp for row,amp in zip(v,[.5,.5j,(-1+1j)/2])}
    out={apply(z,q.gates):amp for z,amp in state.items()}
    for i,(z,amp) in enumerate(state.items()):assert out[z|pack(o[i],q.output_widths,q.inputs)]==amp
    assert {apply(z,q.gates[::-1]):amp for z,amp in out.items()}==state
    assert abs(sum(abs(a)**2 for a in out.values())-1)<1e-15

def test_actual_solver_and_rest():
    c,_=config();kw={k:c[k] for k in ('gravity','nu_liquid','sigma','xi','tau_phase')};kw['shape']=(4,4,8)
    q=ForceDamBreak(**kw);old=DerivedDamBreak(**kw);ref=ThreeDDamBreak(**kw);z,y,x=np.indices(kw['shape']);a=.5*(1-np.tanh(np.maximum(x-2,z-2)/1.5));bg=np.broadcast_to(a.mean((1,2),keepdims=True),a.shape)
    f,h=ref.initialize(a,hydrostatic(a,ref.mat(a)[0],kw['gravity']));fo,ho=f.copy(),h.copy();q.set_hydrostatic_background(bg);old.set_hydrostatic_background(bg)
    for _ in range(8):f,h=q.step(f,h);fo,ho=old.step(fo,ho)
    assert np.max(abs(f-fo))<1e-8 and np.max(abs(h-ho))<1e-8
    kw['sigma']=0.;rest=ForceDamBreak(**kw);f,h=rest.set_hydrostatic_background(bg);ff,hh=rest.step(f,h,freeze=True);assert np.array_equal(f,ff) and np.array_equal(h,hh)

def test_qiskit_export():
    pytest.importorskip('qiskit');q=Force(16,None);qc=q.qiskit();assert qc.num_qubits==q.nqubits and sum(qc.count_ops().values())==len(q.gates)
