"""Run reduced two-fluid dam-release proxy with full-link bounceback.
Classical collision targets, gate-based collision channel and streaming, exact readout.
"""
from pathlib import Path
import json
import numpy as np
import experiment as e
import collision_increment as c
import walls_increment as w
import streaming_optimization as so

def run():
    out=c.ROOT/'increment_results'/'stream_optimized';out.mkdir(parents=True,exist_ok=True)
    gates=w.bounce_gates(ancilla_offset=13);w.verify_bounceback_permutation()
    f=e.initial2(); ref=f.copy(); hist=[f.copy()]; resources=[]; budget=[]; err=masserr=momerr=0.
    masses=f.sum(axis=(0,1,2,3))
    for t in range(12):
        post=e.collide2(f); g=-.012*f[:,:,:,:,0].sum();force=np.array([0.,g]); impulse=w.wall_impulse(post);old=w.total_momentum(f)
        q,m=c.simulate(e.flatten(f),e.flatten(post),9,(1,2,3,4),c.groups2(),gates,extra_ancillas=4); f=e.unflatten(q)
        ref=e.unflatten(w.reference(e.flatten(e.collide2(ref))))
        np.testing.assert_allclose(f,ref,rtol=1e-10,atol=2e-12)
        residual=w.total_momentum(f)-old-force-impulse
        np.testing.assert_allclose(residual,0,atol=2e-12)
        err=max(err,float(abs(f-ref).max()));masserr=max(masserr,float(abs(f.sum(axis=(0,1,2,3))-masses).max()));momerr=max(momerr,float(abs(residual).max()))
        hist.append(f.copy());resources.append(m);budget.append({'step':t+1,'force':force.tolist(),'wall_impulse':impulse.tolist(),'momentum_residual':residual.tolist()})
    fields=[]
    for f in hist:
        r,rho,a,ux,uy=e.macro(f);fields.append(np.stack([r[:,:,0],r[:,:,1],a,1-a,rho,rho/3,ux,uy,np.hypot(ux,uy)]))
    names=['liquid_density','gas_density','liquid_mass_fraction','gas_mass_fraction','density','isothermal_pressure','ux','uy','speed']
    np.savez_compressed(out/'dam_bounceback_fields.npz',populations=hist,fields=fields,names=names,time=np.arange(len(hist)))
    report={'execution':'local NumPy gate statevector; adaptive classical target calculation and exact readout; no QPU','provenance':'factored streaming circuit, exactly equivalent to the recovered full-link permutation','steps':12,'snapshots':13,'wall_basis_tests':512,'wall_stream_gates':so.logical_metrics(gates,9,4),'system_qubits':9,'collision_environment_qubits':4,'stream_work_qubits':4,'total_qubits':17,'max_reference_error':err,'max_phase_mass_error':masserr,'max_momentum_balance_error':momerr,'momentum_budget':budget,'resources':resources,'limitations':'reduced low-density-contrast proxy, not a physical water-air benchmark; no calibrated surface tension; native synthesis and routing not available without Qiskit/backend'}
    (out/'dam_bounceback_validation.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ('momentum_budget','resources')})
if __name__=='__main__':run()
