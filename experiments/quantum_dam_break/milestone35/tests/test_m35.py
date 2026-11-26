import numpy as np
import pytest
from milestone35.arithmetic import Stencil
from milestone35.solver import StencilDamBreak
from milestone34.solver import EquilibriumDamBreak
from milestone21.solver import derivatives,hydrostatic
from milestone35.run import config
from milestone27.solver import ThreeDDamBreak
@pytest.mark.parametrize('k',[24,32,40,48])
@pytest.mark.parametrize('lap',[False,True])
def test_exact_integer(k,lap):
    s=Stencil(k,lap);S=s.S;rng=np.random.default_rng(17);v=rng.integers(-2*S,2*S,(128,19),dtype=np.int64);v=np.vstack([v,np.full(19,-2*S),np.full(19,2*S-1)]);assert np.array_equal(s.evaluate(v),s.reference(v));assert np.all(s.evaluate(v[-2:])==0)
@pytest.mark.parametrize('shape',[(1,1,1),(3,4,5),(4,4,8)])
def test_edge_ghosts(shape):
    a=np.random.default_rng(1).uniform(-1,1,shape);g,l=Stencil().compute(a);r,p=derivatives(a);assert abs(g-r).max()<4e-15;assert abs(l-p).max()<2e-14

def test_manufactured():
    z,y,x=np.indices((7,7,7),dtype=float);a=(x+2*y+3*z)/32;g,l=Stencil().compute(a);assert np.array_equal(g[:,2,2,2],np.array([1,2,3])/32);assert np.all(l[1:-1,1:-1,1:-1]==0)
    a=((x-3)**2+(y-3)**2+(z-3)**2)/32;g,l=Stencil().compute(a);assert l[3,3,3]==6/32;assert np.all(g[:,3,3,3]==0);assert abs(l.sum())<1e-12
    a=np.full((4,4,4),.1);g,l=Stencil().compute(a);assert np.all(g==0) and np.all(l==0)

def test_domain():
    s=Stencil();a=np.ones((3,3,3));
    for bad in (a*2,a*np.nan,a*1e20,a[0]):
        with pytest.raises(ValueError):s.compute(bad)
    with pytest.raises(ValueError):s.evaluate(np.full((1,19),2*s.S,dtype=np.int64))

def test_step_rest():
    c,_=config();kw={k:c[k] for k in ('gravity','nu_liquid','sigma','xi','tau_phase')};kw['shape']=(4,4,8);q=StencilDamBreak(**kw);o=EquilibriumDamBreak(**kw);r=ThreeDDamBreak(**kw);z,y,x=np.indices(kw['shape']);a=.5*(1-np.tanh(np.maximum(x-2,z-2)/1.5));bg=np.broadcast_to(a.mean((1,2),keepdims=True),a.shape);f,h=r.initialize(a,hydrostatic(a,r.mat(a)[0],kw['gravity']));fo,ho=f.copy(),h.copy();q.set_hydrostatic_background(bg);o.set_hydrostatic_background(bg)
    for _ in range(16):f,h=q.step(f,h);fo,ho=o.step(fo,ho)
    assert abs(f-fo).max()<1e-10 and abs(h-ho).max()<1e-10
    kw['sigma']=0.;s=StencilDamBreak(**kw);f,h=s.set_hydrostatic_background(bg);ff,hh=s.step(f,h,freeze=True);assert np.array_equal(f,ff) and np.array_equal(h,hh)

@pytest.mark.parametrize('lap',[False,True])
def test_compact(lap):
    s=Stencil(48,lap);q=Stencil(48,lap,compact=True);S=s.S;rng=np.random.default_rng(71);v=rng.integers(-2*S,2*S,(128,19),dtype=np.int64);assert np.array_equal(s.evaluate(v),q.evaluate(v));assert q.resources()['gates']<s.resources()['gates'];assert q.nqubits<s.nqubits

@pytest.mark.parametrize('shape',[(2,2,2),(4,4,8)])
def test_neighbor_address(shape):
    from milestone35.neighbor_address import NeighborAddress
    q=NeighborAddress(shape);z,y,x,i=np.indices((*shape,19));v=np.stack((x,y,z,i),axis=-1).reshape(-1,4);assert np.array_equal(q.evaluate(v),q.reference(v))
    with pytest.raises(ValueError):q.evaluate(np.array([[0,0,0,19]]))

@pytest.mark.parametrize('shape',[(2,2,2),(2,2,4)])
def test_neighbor_bank_read(shape):
    from milestone35.neighbor_read import NeighborRead
    q=NeighborRead(shape,8);z,y,x,i=np.indices((*shape,19));a=np.stack((x,y,z,i),axis=-1).reshape(-1,4);bank=np.random.default_rng(75).integers(-128,128,(len(a),q.cells),dtype=np.int64);v=np.column_stack((a,bank));assert np.array_equal(q.evaluate(v),q.reference(v))
