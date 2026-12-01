import numpy as np
import pytest
import experiment as e
import collision_increment as c
import walls_increment as w
import qpu_increment as q
import streaming_optimization as so

@pytest.mark.parametrize('ratio',[1.,10.,100.,1000/1.2])
@pytest.mark.parametrize('coupled',[False,True])
def test_collision(ratio,coupled):
    f=c.example(11,ratio);t=c.bgk1(f,(.45,.85),coupled)
    z,_=c.simulate(c.flat1(f),c.flat1(t),5,(1,2),c.groups1());z=c.unflat1(z)
    np.testing.assert_allclose(z,c.bgk1_reference(f,(.45,.85),coupled),atol=2e-12,rtol=1e-12)
    np.testing.assert_allclose(z.sum(1),f.sum(1),atol=2e-12)
    j=c.moment(z)-c.moment(f);np.testing.assert_allclose(j.sum(1) if coupled else j,0,atol=2e-12)
    assert np.min(z)>=0

def test_transition_empty_and_extreme():
    a=np.array([0.,.5,.5]);b=np.array([2/3,1/6,1/6]);t=c.transition(a,b)
    np.testing.assert_allclose(t.sum(0),1);np.testing.assert_allclose(t@a,b);assert (t>=0).all()

def test_equilibrium():
    f=np.broadcast_to(c.W[None,:,None]*np.array([3.,1.]),(4,3,2)).copy()
    np.testing.assert_allclose(c.bgk1(f),f,atol=1e-14)

def test_invalid_parameters():
    with pytest.raises(ValueError):c.bgk1(c.example(),(0.,1.))

def test_dilation_arbitrary_phases_and_invalid():
    # Quantum channel output diagonal must not depend on unknown input phases.
    f=c.example();t=c.bgk1(f);a=c.flat1(f);b=c.flat1(t);g=c.dilation(a,b,5,(1,2),c.groups1());p=e.encode(a,True)
    rng=np.random.default_rng(42);s=np.zeros(128,complex);s[:32]=np.sqrt(p)*np.exp(1j*rng.uniform(-np.pi,np.pi,32));e.evolve(s,g)
    np.testing.assert_allclose((abs(s.reshape(4,32))**2).sum(0),e.encode(b,True),atol=1e-13)
    for i in range(32):
        if ((i>>1)&3)==3:
            z=np.zeros(128);z[i]=1;np.testing.assert_array_equal(e.evolve(z,g),np.eye(128)[i])

def test_bounceback_all_states():assert w.verify_bounceback_permutation()

def test_legacy_bounceback_all_states():e.test_permutation(9,w.legacy_bounce_gates(),w.reference)

def test_bounceback_complex_superposition():
    rng=np.random.default_rng(41);source=rng.normal(size=512)+1j*rng.normal(size=512);source/=np.linalg.norm(source)
    state=np.zeros(1<<13,complex);state[:512]=source
    result=e.evolve(state,w.bounce_gates())
    expected=np.zeros_like(state);expected[:512]=w.reference(source)
    np.testing.assert_allclose(result,expected,atol=1e-15)

def test_bounceback_logical_resource_reduction():
    old=so.logical_metrics(w.legacy_bounce_gates(),9,0)
    new=so.logical_metrics(w.bounce_gates(),9,4)
    assert old['logical_gate_count']==378
    assert new['logical_gate_count']==42
    assert new['max_controls']<old['max_controls']
    assert new['work_ancillas']==4

def test_qpu_specs():
    s=q.specs();assert len(s)==5;assert all(i['qubits']==7 for i in s);assert max(i['max_controls'] for i in s[:4])==4

def test_no_fixed_stochastic_collision():
    # Use valid low-Mach equilibria: BGK fixes both +/- 0.5 states, but moves
    # their positive midpoint toward the zero-velocity equilibrium. This rules
    # out one stochastic matrix on classical populations; the pure-amplitude
    # CPTP-channel obstruction is derived separately in collision_validation.py.
    def equilibrium(u):
        return np.array([2/3-u*u,(1-3*u+3*u*u)/6,(1+3*u+3*u*u)/6])
    plus=np.broadcast_to(equilibrium(.5)[None,:,None],(4,3,2)).copy()
    minus=np.broadcast_to(equilibrium(-.5)[None,:,None],(4,3,2)).copy()
    midpoint=(plus+minus)/2
    omega=(.45,.85)
    np.testing.assert_allclose(c.bgk1(plus,omega,True),plus,atol=1e-14)
    np.testing.assert_allclose(c.bgk1(minus,omega,True),minus,atol=1e-14)
    relaxed_midpoint=c.bgk1(midpoint,omega,True)
    assert np.min(midpoint)>=0 and np.min(relaxed_midpoint)>=0
    assert np.max(np.abs(relaxed_midpoint-midpoint))>1e-3
    assert np.max(np.abs(relaxed_midpoint-(c.bgk1(plus,omega,True)+c.bgk1(minus,omega,True))/2))>1e-3
