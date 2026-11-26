import numpy as np
import pytest
from milestone29.solver import AuditedDamBreak
from milestone28.solver import QuantumMacroDamBreak
from milestone27.solver import ThreeDDamBreak
from milestone28.arithmetic import JointMacros
from milestone21.solver import hydrostatic

KW=dict(shape=(4,4,8),gravity=6.25e-5,nu_liquid=.00125,sigma=0.,xi=3.,tau_phase=.725)
def test_matching_background_exact_rest():
    q=AuditedDamBreak(**KW);z,y,x=np.indices(KW['shape']);a=np.broadcast_to(.5*(1-np.tanh((z[:,0:1,0:1]-1.4)/1.5)),KW['shape']);f,h=q.set_hydrostatic_background(a)
    ff,hh=q.step(f,h,'gate',freeze=True);assert np.array_equal(ff,f) and np.array_equal(hh,h)
    assert np.array_equal(q._collide_hydro(q,f,h,'gate')[0],q.reference_collision['gate'])

def test_reference_bypasses_quantization():
    q=AuditedDamBreak(**KW);r=ThreeDDamBreak(**KW);z,y,x=np.indices(KW['shape']);a=.5*(1-np.tanh(np.maximum(x-2,z-2)/1.5));f,h=r.initialize(a,hydrostatic(a,r.mat(a)[0],KW['gravity']));bg=np.broadcast_to(a.mean((1,2),keepdims=True),a.shape);q.set_hydrostatic_background(bg);r.set_hydrostatic_background(bg)
    calls=q.macro_calls;fq,hq=q.step(f,h,'reference');fr,hr=r.step(f,h,'reference');assert q.macro_calls==calls;assert np.array_equal(fq,fr) and np.array_equal(hq,hr)

@pytest.mark.parametrize('k',[40,48])
def test_precision_endpoint_roundoff(k):
    c=JointMacros(k,998/1.2,.001/.000018,.00125);S=1<<k;v=np.zeros((3,26));v[0,19:22]=np.array([.49,.49,-.98])/S;v[1,19]=1;v[2,19]=0
    q=c.evaluate(np.rint(v*S).astype(np.int64))/S
    assert np.all(abs(q[:,0]-v[:,19:].sum(1))<=3.5/S);assert np.all(q[:,5:]>0)

def test_short_from_initial():
    q=AuditedDamBreak(**KW);r=ThreeDDamBreak(**KW);z,y,x=np.indices(KW['shape']);a=.5*(1-np.tanh(np.maximum(x-2,z-2)/1.5));f,h=r.initialize(a,hydrostatic(a,r.mat(a)[0],KW['gravity']));bg=np.broadcast_to(a.mean((1,2),keepdims=True),a.shape);q.set_hydrostatic_background(bg);r.set_hydrostatic_background(bg);fr,hr=f.copy(),h.copy()
    for _ in range(16):f,h=q.step(f,h,'gate');fr,hr=r.step(fr,hr,'gate')
    assert max(np.max(abs(f-fr)),np.max(abs(h-hr)))<1e-8
