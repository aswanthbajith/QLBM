import numpy as np
import pytest
from milestone30.run import config
from milestone30.channel import Channel,analytic,stream,face_div
from milestone30.benchmarks import shear
from milestone21.solver import C19,W19,CS2
from milestone27.solver import ThreeDDamBreak
from milestone29.solver import AuditedDamBreak

@pytest.mark.parametrize('refine',[.5,1,2])
def test_physical_scaling(refine):
    c,si=config(refine)
    assert abs(si['modeled_nu_m2_s']/(.001/998)-1)<1e-14
    assert abs(si['modeled_sigma_N_m']/.072-1)<1e-14
    assert abs(si['duration_s']-config()[1]['duration_s'])<1e-14
    assert c['xi']/c['H']==pytest.approx(3/10.4)

def test_single_fluid_poisseuille():
    n=32;g=1e-10;nu=config()[0]['nu_liquid'];ref,_=analytic(n,3,g,1,1,nu)
    z=np.arange(n)+.5;exact=g*z*(n-z)/(2*nu)
    assert np.max(abs(ref-exact))<1e-11
    ch=Channel(n,3,ratio=1,mu_ratio=1,nu=nu,g=g);_,u,res,r=ch.steady_linear()
    assert np.linalg.norm(u-ref)/np.linalg.norm(ref)<.01 and res<1e-14 and r<1

def test_shear_viscosity():
    nu=config()[0]['nu_liquid']
    assert shear(32,nu)['relative_error']<.004
    assert shear(64,nu)['relative_error']<shear(32,nu)['relative_error']

def test_sharp_interface_improvement_candidate():
    nu=config()[0]['nu_liquid'];c=Channel(32,0,nu=nu,g=1e-10);_,u,_,_=c.steady_linear();ref,_=analytic(32,0,c.g,c.ratio,c.mu_ratio,nu)
    c.variant='face_harmonic';_,v,res,r=c.steady_linear()
    assert np.linalg.norm(v-ref)<.15*np.linalg.norm(u-ref) and res<1e-14 and r<1

def test_stream_and_flux_conservation():
    rng=np.random.default_rng(41);f=rng.normal(size=(19,16,1,1));g=stream(f)
    assert np.sort(g.ravel()).tolist()==np.sort(f.ravel()).tolist()
    u=rng.normal(size=16);k=rng.uniform(.1,2,16);d=face_div(u,k)
    assert d.sum()==pytest.approx(-2*k[-1]*u[-1]-2*k[0]*u[0])

def test_calibrated_gate_matches_reference_small_grid():
    c,_=config();kw={k:c[k] for k in ('gravity','nu_liquid','sigma','xi','tau_phase')};kw['shape']=(4,4,8)
    r=ThreeDDamBreak(**kw);q=AuditedDamBreak(**kw,k=40);z,y,x=np.indices(kw['shape']);a=.5*(1-np.tanh((x-2)/1.5));f,h=r.initialize_gauge(a,np.zeros_like(a));fg,hg=f.copy(),h.copy()
    for _ in range(4):
        f,h=r.step(f,h,'reference');fg,hg=q.step(fg,hg,'gate')
    assert np.max(abs(f-fg))<1e-9 and np.max(abs(h-hg))<1e-9
