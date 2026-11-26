import numpy as np
import pytest
from milestone34.arithmetic import Equilibrium
from milestone34.solver import EquilibriumDamBreak
from milestone33.solver import MomentDamBreak
from milestone27.solver import ThreeDDamBreak
from milestone33.run import config
from milestone21.solver import hydrostatic,equilibrium,weights,dot,W7
from milestone18.transport import C7,C19

@pytest.mark.parametrize('phase',[False,True])
@pytest.mark.parametrize('k',[24,32,40,48])
@pytest.mark.parametrize('compact',[False,True])
def test_exact_and_moments(phase,k,compact):
    q=Equilibrium(k,phase,compact=compact);S=q.S;rng=np.random.default_rng(12);v=np.rint(np.column_stack([rng.uniform(0,1,128) if phase else rng.uniform(-1.9,1.9,128),rng.uniform(-.249,.249,(128,3))])*S).astype(np.int64)
    v=np.vstack((v,[[0,0,0,0],[S,-S//4+1,S//4-1,-1],[1,1,-1,0]]));actual=q.evaluate(v);assert np.array_equal(actual,q.reference(v));assert np.array_equal(actual.sum(1),(8 if phase else 72)*v[:,0]);
    expected=np.array([[8*((int(a)*int(u)+S//2)//S) for u in row] for a,*row in v.tolist()],np.int64) if phase else 72*v[:,1:]
    assert np.array_equal(actual@q.c,expected)

@pytest.mark.parametrize('phase',[False,True])
def test_float_equilibrium(phase):
    q=Equilibrium(40,phase);r=np.random.default_rng(31);p=r.uniform(0,1,(4,4,8));u=r.uniform(-.08,.08,(3,4,4,8));out=q.compute(p,u);ref=weights(W7)*p*(1+4*dot(C7,u)) if phase else equilibrium(p,u);assert abs(out-ref).max()<2e-12
    with pytest.raises(ValueError):q.compute(p,u+1)
    with pytest.raises(ValueError):q.compute(p*np.nan,u)

def test_step_and_rest():
    c,_=config();kw={k:c[k] for k in ('gravity','nu_liquid','sigma','xi','tau_phase')};kw['shape']=(4,4,8);q=EquilibriumDamBreak(**kw);old=MomentDamBreak(**kw);r=ThreeDDamBreak(**kw);z,y,x=np.indices(kw['shape']);a=.5*(1-np.tanh(np.maximum(x-2,z-2)/1.5));bg=np.broadcast_to(a.mean((1,2),keepdims=True),a.shape);f,h=r.initialize(a,hydrostatic(a,r.mat(a)[0],kw['gravity']));fo,ho=f.copy(),h.copy();q.set_hydrostatic_background(bg);old.set_hydrostatic_background(bg)
    for _ in range(32):f,h=q.step(f,h);fo,ho=old.step(fo,ho)
    assert abs(f-fo).max()<1e-8 and abs(h-ho).max()<1e-8
    kw['sigma']=0.;s=EquilibriumDamBreak(**kw);f,h=s.set_hydrostatic_background(bg);ff,hh=s.step(f,h,freeze=True);assert np.array_equal(f,ff) and np.array_equal(h,hh)

@pytest.mark.parametrize('phase',[False,True])
def test_domain_rejection(phase):
    q=Equilibrium(40,phase);p=np.zeros((1,1,1));u=np.zeros((3,1,1,1))
    with pytest.raises(ValueError):q.compute(p+1e100,u)
    with pytest.raises(ValueError):q.compute(p,u+1e100)
    with pytest.raises(ValueError):q.evaluate(np.array([[0,np.iinfo(np.int64).min,0,0]],dtype=np.int64))
