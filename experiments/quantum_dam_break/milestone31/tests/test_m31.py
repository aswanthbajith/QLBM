import numpy as np
import pytest
from milestone31.arithmetic import Derived,JointDerived
from milestone31.solver import DerivedDamBreak
from milestone30.run import config
from milestone21.solver import hydrostatic
from milestone27.solver import ThreeDDamBreak
from milestone29.solver import AuditedDamBreak

@pytest.mark.parametrize('k',[24,32,40,48])
def test_derived_exact(k):
    d=Derived(k);S=1<<k;rng=np.random.default_rng(311);a=np.r_[0.,1.,np.geomspace(1e-8,1,80),rng.uniform(0,1,130)]
    c,_=config();rho=np.rint(S*(1/(998/1.2)+(1-1/(998/1.2))*a)).astype(np.int64);mu=np.rint(S*c['nu_liquid']*(.018+.982*a)).astype(np.int64)
    P=rng.integers(-2*S,2*S,len(a));v=np.column_stack((P,rho,mu));actual=d.evaluate(v)
    expected=[]
    for p,r,m in v.tolist():
        expected.append(((p*r+S//2)//S,(m*S+r//2)//r,2*S-(12*m*S+(r+6*m)//2)//(r+6*m)))
    assert np.array_equal(actual,expected)
    assert np.all(actual[:,1]>0) and np.all(actual[:,2]<2*S)
    assert np.max(abs(actual[:,0]/S-rho/S*P/S))<=.5001/S
    assert np.max(abs(actual[:,1]/S-mu/rho))<=.5001/S
    assert np.max(abs(actual[:,2]/S-2*rho/(rho+6.*mu)))<=.501/S

def test_domain():
    d=Derived(40);S=d.S
    for v in ([0,0,1],[0,-1,1],[0,S,0],[0,S,1<<d.mb],[0,1,100],[(1<<47)-1,2*S-1,1]):
        with pytest.raises(ValueError):d.evaluate([v])

def test_composed_and_complex():
    c,_=config();k=32;S=1<<k;q=JointDerived(k,998/1.2,.001/.000018,c['nu_liquid']);v=np.zeros((2,26),np.int64);v[:,19]=[0,S];v[:,0]=[-S//3,S//5]
    result=q.evaluate(v);assert np.array_equal(result[:,:7],q.macros.evaluate(v));assert np.array_equal(result[:,7:],q.derived.reference(result[:,[1,5,6]]))
    def pack(row,widths,offset=0):
        z=0
        for val,w in zip(row,widths):z|=(int(val)&((1<<w)-1))<<offset;offset+=w
        return z
    def permute(z,gates):
        for t,a,b in gates:
            if (a<0 or (z>>int(a))&1) and (b<0 or (z>>int(b))&1):z^=1<<int(t)
        return z
    state={pack(v[0],q.input_widths):1/np.sqrt(2),pack(v[1],q.input_widths):1j/np.sqrt(2)}
    out={permute(z,q.gates):amp for z,amp in state.items()};assert len(out)==2
    for i,z in enumerate(state):assert out[z|pack(result[i],q.output_widths,q.inputs)]==state[z]
    assert {permute(z,q.gates[::-1]):amp for z,amp in out.items()}==state

def test_hydrostatic_and_local_integration():
    c,_=config();kw={k:c[k] for k in ('gravity','nu_liquid','sigma','xi','tau_phase')};kw['shape']=(4,4,8)
    q=DerivedDamBreak(**kw);old=AuditedDamBreak(**kw);ref=ThreeDDamBreak(**kw);z,y,x=np.indices(kw['shape']);a=.5*(1-np.tanh(np.maximum(x-2,z-2)/1.5));bg=np.broadcast_to(a.mean((1,2),keepdims=True),a.shape)
    f,h=ref.initialize(a,hydrostatic(a,ref.mat(a)[0],kw['gravity']));fo,ho=f.copy(),h.copy()
    q.set_hydrostatic_background(bg);old.set_hydrostatic_background(bg)
    for _ in range(8):f,h=q.step(f,h);fo,ho=old.step(fo,ho)
    assert np.max(abs(f-fo))<1e-8 and np.max(abs(h-ho))<1e-8
    kw['sigma']=0.;rest=DerivedDamBreak(**kw);f,h=rest.set_hydrostatic_background(bg);ff,hh=rest.step(f,h,freeze=True);assert np.array_equal(f,ff) and np.array_equal(h,hh)

def test_qiskit_export():
    pytest.importorskip('qiskit');q=Derived(24);qc=q.qiskit();assert qc.num_qubits==q.nqubits and sum(qc.count_ops().values())==len(q.gates)
