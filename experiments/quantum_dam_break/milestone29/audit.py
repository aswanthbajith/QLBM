"""Verify actual macros and quantify the hydrostatic cache mismatch.
Fixed-point input quantization is explicitly separated from gate evaluation.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone28.arithmetic import JointMacros
from milestone28.solver import QuantumMacroDamBreak
from milestone29.solver import AuditedDamBreak
from milestone27.solver import ThreeDDamBreak
from milestone27.run import initial_fraction
from milestone21.solver import hydrostatic,CS2,C19
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone27/results/gate'

def main():
    c=json.loads((BASE/'report.json').read_text())['configuration'];shape=tuple(c['shape']);kw={k:c[k] for k in ('gravity','nu_liquid','sigma','xi','tau_phase')};kw['shape']=shape
    r=ThreeDDamBreak(**kw);a=initial_fraction(shape,c['reservoir_width']);f,h=r.initialize(a,hydrostatic(a,r.mat(a)[0],c['gravity']));final=np.load(BASE/'final_populations.npz');cases=[('initial',f,h),('final',final['f'],final['h'])]
    precision=[]
    for k in (24,32,40,48):
        S=1<<k;m=JointMacros(k,r.ratio,r.mu_ratio,r.nu_liquid)
        for name,f,h in cases:
            v=np.concatenate((f,h)).reshape(26,-1).T;ticks=np.rint(v*S).astype(np.int64);out=m.evaluate(ticks,verify=True);q=out/S
            exact=np.column_stack([ticks[:,19:].sum(1),ticks[:,:19].sum(1),ticks[:,:19]@C19]);mat=np.array([[(lo*S+int(x)*(hi-lo)+S//2)//S for lo,hi in m.materials.coefficients] for x in exact[:,0]],np.int64)
            assert np.array_equal(out,np.column_stack((exact,mat)))
            av=h.sum(0);rho,mu,nu=r.mat(av);ref=np.column_stack([av.ravel(),f.sum(0).ravel(),f.reshape(19,-1).T@C19,rho.ravel(),mu.ravel()]);err=abs(q-ref)
            precision.append(dict(bits=k,case=name,integer_errors=0,errors=dict(zip(['alpha','P','jx','jy','jz','rho','mu'],map(float,err.max(0)))),max_relative_rho_error=float((err[:,5]/ref[:,5]).max()),max_relative_mu_error=float((err[:,6]/ref[:,6]).max()),max_relative_nu_error=float(np.max(abs((q[:,6]/q[:,5])/nu.ravel()-1))),quantized_phase_sum_error=float(abs(q[:,0].sum()-av.sum())),phase_outside_exact_interval=int(((q[:,0]<0)|(q[:,0]>1)).sum())))
    # Verify concrete stationary discrepancy on the full geometry, capillarity off.
    bg=np.broadcast_to(a.mean((1,2),keepdims=True),shape);kw['sigma']=0.;m28=QuantumMacroDamBreak(**kw);m29=AuditedDamBreak(**kw)
    f,h=m28.set_hydrostatic_background(bg);f2,h2=m29.set_hydrostatic_background(bg);assert np.array_equal(f,f2) and np.array_equal(h,h2)
    errs={}
    for label,model in [('M28',m28),('M29',m29)]:
        collision=model._collide_hydro(model,f,h,'gate')[0];res=collision-model.reference_collision['gate'];ff,hh=model.step(f,h,'gate',freeze=True)
        errs[label]=dict(cache_residual_max=float(np.max(abs(res))),frozen_step_population_error=float(np.max(abs(ff-f))),phase_population_error=float(np.max(abs(hh-h))),decoded_rest_speed=float(np.linalg.norm(model.decode(f,h)[5],axis=0).max()))
    # Exact physical endpoint versus rounding of signed populations.
    S=1<<40;v=np.zeros((1,26));v[0,19:22]=np.array([.49,.49,-.98])/S;out=JointMacros(40,r.ratio,r.mu_ratio,r.nu_liquid).evaluate(np.rint(v*S).astype(np.int64));endpoint=dict(exact_phase=float(v[:,19:].sum()),quantized_phase=float(out[0,0]/S),explanation='Independent population rounding can put an exactly zero phase sum one tick below zero; not clipped. Bound 7/(2*S) for phase input rounding.')
    result=dict(precision=precision,hydrostatic_cache=errs,signed_rounding_endpoint=endpoint,analytical_phase_rounding_bound=3.5/(1<<40),M28_animation_frames=[1280,1284,1288,1292,1296],M27_animation_frames=list(range(0,1281,64)),M28_covered_duration_fraction=16/1280)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
