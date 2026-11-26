import numpy as np
import pytest
from milestone33.solver import HYDRO,PHASE,hydro,phase,MomentDamBreak
from milestone33.unitary import MomentUnitary
from milestone19.collision import M19,M7,collide
from milestone21.solver import hydro_collision,hydrostatic
from milestone32.solver import ForceDamBreak
from milestone27.solver import ThreeDDamBreak
from milestone30.run import config

@pytest.mark.parametrize('U,M',[(HYDRO,M19),(PHASE,M7)])
def test_all_basis_and_padding(U,M):
    I=np.eye(U.dim);A=I.copy();A[:U.q,:U.q]=M
    assert np.max(abs(U.apply(I)-A))<2e-14
    assert np.max(abs(U.apply(U.apply(I),True)-I))<2e-14
    assert np.array_equal(U.apply(I)[U.q:,U.q:],I[U.q:,U.q:])
    assert not np.any(U.apply(I)[:U.q,U.q:])
    for typ,a,b,*_ in U.gates:
        if typ!=2:assert (int(a)^int(b)).bit_count()==1

@pytest.mark.parametrize('U,M',[(HYDRO,M19),(PHASE,M7)])
def test_complex_position_entanglement(U,M):
    rng=np.random.default_rng(123);x=rng.normal(size=(U.dim,16))+1j*rng.normal(size=(U.dim,16));x/=np.linalg.norm(x);A=np.eye(U.dim);A[:U.q,:U.q]=M;y=U.apply(x)
    assert np.max(abs(y-A@x))<2e-14
    assert abs(np.linalg.norm(y)-1)<2e-14
    assert np.max(abs(U.apply(y,True)-x))<2e-14
    assert np.max(abs(y.conj().T@y-x.conj().T@x))<2e-14

def test_reject_nonorthogonal():
    with pytest.raises(ValueError):MomentUnitary(np.ones((3,3)))

def test_collisions():
    rng=np.random.default_rng(21);f,eq,src=rng.uniform(-.01,.01,(3,19,3,2,4));rates=rng.uniform(.7,1.99,(19,3,2,4));rates[:4]=0
    a=hydro(f,eq,src,rates);b=hydro_collision(f,eq,src,rates,'gate');assert np.max(abs(a-b))<2e-14
    assert np.max(abs((M19@(a-f-src).reshape(19,-1))[:4]))<2e-14
    f,eq,src=rng.uniform(-.01,.01,(3,7,3,2,4));rates=np.array([0.]+[1.3]*6)
    a=phase(f,eq,src,rates);b=collide(f,eq,src,M7,rates,'gate',bound=.25);assert np.max(abs(a-b))<2e-14
    assert np.max(abs((a-f-src).sum(0)))<2e-14

def test_integration_and_rest():
    c,_=config();kw={k:c[k] for k in ('gravity','nu_liquid','sigma','xi','tau_phase')};kw['shape']=(4,4,8)
    q=MomentDamBreak(**kw);old=ForceDamBreak(**kw);r=ThreeDDamBreak(**kw);z,y,x=np.indices(kw['shape']);a=.5*(1-np.tanh(np.maximum(x-2,z-2)/1.5));bg=np.broadcast_to(a.mean((1,2),keepdims=True),a.shape)
    f,h=r.initialize(a,hydrostatic(a,r.mat(a)[0],kw['gravity']));fo,ho=f.copy(),h.copy();q.set_hydrostatic_background(bg);old.set_hydrostatic_background(bg)
    for _ in range(32):f,h=q.step(f,h);fo,ho=old.step(fo,ho)
    assert np.max(abs(f-fo))<1e-8 and np.max(abs(h-ho))<1e-8
    kw['sigma']=0.;rest=MomentDamBreak(**kw);f,h=rest.set_hydrostatic_background(bg);ff,hh=rest.step(f,h,freeze=True);assert np.array_equal(f,ff) and np.array_equal(h,hh)

@pytest.mark.parametrize('U,M',[(HYDRO,M19),(PHASE,M7)])
def test_qiskit(U,M):
    pytest.importorskip('qiskit');from qiskit.quantum_info import Operator
    A=np.eye(U.dim);A[:U.q,:U.q]=M
    assert np.max(abs(Operator(U.qiskit()).data-A))<1e-10
