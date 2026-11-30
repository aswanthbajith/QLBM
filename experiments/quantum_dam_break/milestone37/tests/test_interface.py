import numpy as np
import pytest

from interface_source.circuit import Product, phase_source
from milestone37.audit import edge_inputs
from milestone37.circuit import circuit
from milestone37.grid_study import front_position
from milestone37.stress_study import continuum, one_sided_tractions
from milestone37.reduced_demo import run as run_reduced_demo


@pytest.mark.parametrize('k',[24,32,40,48])
def test_near_cutoff_and_signed_ticks(k):
    q = circuit(k)
    a = edge_inputs(q)
    got = q.evaluate(a)
    np.testing.assert_array_equal(got,q.reference(a))
    assert set(np.unique(got[:,-1])) == {0,1}
    assert np.all(got[got[:,-1] == 0,:-1] == 0)


def test_constant_and_zero_source():
    q = circuit(48)
    for value in (0.,.5,1.):
        a = np.full((3,4,5),value)
        np.testing.assert_array_equal(q.source(a,3),np.zeros((7,*a.shape)))


def test_edge_extended_gradient_orientation():
    q = circuit(48)
    a = np.linspace(.1,.9,7)[None,None,:]*np.ones((3,4,1))
    normal = q.evaluate(q.inputs_from_field(a))[:,:3]
    np.testing.assert_array_equal(normal,np.tile([q.S,0,0],(a.size,1)))
    source = q.source(a,3)
    np.testing.assert_allclose(source[1],a*(1-a)/6,rtol=0,atol=1e-15)
    np.testing.assert_array_equal(source[2],-source[1])
    assert not source[3:].any()


def test_input_shapes_and_fixed_point_range():
    with pytest.raises(ValueError,match='three normal'):
        phase_source(np.ones((1,1,1,1)),np.full((1,1,1),.25))
    with pytest.raises(ValueError,match='quantized'):
        Product(4).execute(np.array([.5]),np.array([1.98]))
    np.testing.assert_equal(Product(4).execute(np.array([.5]),np.array([1.9375]))[0],[16])
    with pytest.raises(ValueError):
        circuit(48).source(np.ones((2,2,2)),0)


def test_interpolated_front_and_censoring():
    a = np.array([.8,.7,.3,.1]).reshape(1,1,4)
    crossing, wall = front_position(a)
    assert crossing == 2 and not wall
    assert front_position(a[:,:,::-1]) == (4.,True)


def test_analytic_stress_and_wall_conditions():
    z=np.arange(32,dtype=float)+.5
    rho,mu=np.array([1.,.01]),np.array([.001,.00002])
    u,tau,_=continuum(z,32,rho,mu,1e-6)
    np.testing.assert_allclose(one_sided_tractions(u,mu),[tau,tau],rtol=1e-10)
    np.testing.assert_allclose(continuum(np.array([0.,32.]),32,rho,mu,1e-6)[0],0,atol=1e-13)


def test_reduced_demo_accepts_short_prefix(tmp_path):
    result = run_reduced_demo(steps=2, output=tmp_path / "hybrid_prefix")
    assert result["status"] == "passed"
    assert result["steps"] == 2
    assert (tmp_path / "hybrid_prefix.json").is_file()
    assert (tmp_path / "hybrid_prefix_fields.npz").is_file()
