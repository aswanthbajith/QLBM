import numpy as np
import pytest
from milestone36.arithmetic import InterfacePolynomial
from milestone36.solver import PolynomialDamBreak
from milestone35.solver import StencilDamBreak
from milestone35.run import config
from milestone27.solver import ThreeDDamBreak
from milestone21.solver import hydrostatic
@pytest.mark.parametrize('k',[24,32,40,48])
def test_exact(k):
    q=InterfacePolynomial(k);S=q.S;r=np.random.default_rng(82);v=np.column_stack((r.integers(0,S+1,128),r.integers(-5*S,5*S+1,128)));v=np.vstack([v,[[0,0],[S,0],[S//2,0],[S//4,S//8],[3*S//4,-S//8],[-1,0],[S+1,0]]]);z=q.evaluate(v);assert np.array_equal(z,q.reference(v));assert np.all(z[-7:-5]==0);assert z[-5,1]==0 and z[-5,2]==0
@pytest.mark.parametrize('xi',[1.,2.,3.,4.])
def test_physics(xi):
    q=InterfacePolynomial(48,xi);a=np.linspace(0,1,129);l=np.linspace(-2,2,129);sigma=4.971410711330917e-6;m,s=q.compute(a,l,sigma);assert abs(m-(48*sigma/xi*a*(a-1)*(a-.5)-1.5*sigma*xi*l)).max()<1e-17;assert abs(s-4*a*(1-a)/xi).max()<1e-14
    m0,s0=q.compute(a,l,0);assert np.all(m0==0) and np.array_equal(s,s0)
def test_domain():
    q=InterfacePolynomial();S=q.S
    for v in ([[2*S,0]],[[0,6*S]],[[0,-6*S]]):
        with pytest.raises(ValueError):q.evaluate(np.array(v))
    with pytest.raises(ValueError):q.compute(np.array([np.nan]),np.array([0.]),1.)
    with pytest.raises(ValueError):q.compute(np.array([.5]),np.array([0.]),-1.)
def test_integrated():
    c,_=config();kw={k:c[k] for k in ('gravity','nu_liquid','sigma','xi','tau_phase')};kw['shape']=(4,4,8);q=PolynomialDamBreak(**kw);o=StencilDamBreak(**kw);r=ThreeDDamBreak(**kw);z,y,x=np.indices(kw['shape']);a=.5*(1-np.tanh(np.maximum(x-2,z-2)/1.5));bg=np.broadcast_to(a.mean((1,2),keepdims=True),a.shape);f,h=r.initialize(a,hydrostatic(a,r.mat(a)[0],kw['gravity']));fo,ho=f.copy(),h.copy();q.set_hydrostatic_background(bg);o.set_hydrostatic_background(bg)
    for _ in range(16):f,h=q.step(f,h);fo,ho=o.step(fo,ho)
    assert abs(f-fo).max()<1e-10 and abs(h-ho).max()<1e-10
    kw['sigma']=0.;q=PolynomialDamBreak(**kw);f,h=q.set_hydrostatic_background(bg);ff,hh=q.step(f,h,freeze=True);assert np.array_equal(f,ff) and np.array_equal(h,hh)
@pytest.mark.parametrize('xi',[1.5,3.,6.])
def test_compact(xi):
    q=InterfacePolynomial(48,xi);c=InterfacePolynomial(48,xi,compact=True);S=q.S;eps=int(np.ceil(1e-10*S));r=np.random.default_rng(92);v=np.column_stack((r.integers(-eps,S+eps+1,128),r.integers(-5*S,5*S+1,128)));v=np.vstack((v,[[-eps,5*S],[S+eps,-5*S],[0,0],[S,0],[S//2,0]]));assert np.array_equal(q.evaluate(v),c.evaluate(v));assert c.nqubits<q.nqubits and c.resources()['gates']<q.resources()['gates']

def test_joint_stencil():
    from milestone36.joint import JointInterface
    q=JointInterface();S=q.S;r=np.random.default_rng(42);v=r.integers(0,S+1,(64,19),dtype=np.int64);v=np.vstack((v,np.zeros(19,np.int64),np.full(19,S,np.int64)));assert np.array_equal(q.evaluate(v),q.reference(v));assert np.all(q.evaluate(v[-2:])==0)
    a=r.uniform(0,1,(4,4,8));g,l,m,k=q.compute(a,1e-5);from milestone35.arithmetic import Stencil
    rg,rl=Stencil().compute(a);rm,rk=InterfacePolynomial().compute(a,rl,1e-5);assert np.array_equal(g,rg) and np.array_equal(l,rl) and abs(m-rm).max()<1e-17 and abs(k-rk).max()<1e-14

def test_norm_squared():
    from milestone36.norm_squared import GradientNormSquared
    from math import isqrt
    q=GradientNormSquared();S=q.S;b=isqrt(q.cut);r=np.random.default_rng(42);v=np.vstack((r.integers(-7*S,7*S+1,(100,3)),[[0,0,0],[b,0,0],[b+1,0,0],[-b,0,0],[-b-1,0,0]]));z=q.evaluate(v);assert np.array_equal(z,q.reference(v));n,m=q.decode(z);assert m[-5:].tolist()==[False,False,True,False,True];assert abs(n-np.sum((v/(12*S))**2,axis=1)).max()<1e-15
