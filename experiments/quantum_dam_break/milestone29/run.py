"""Full initial-to-final gate replay compared with immutable M27 gate outputs."""
from pathlib import Path
import sys,json,csv,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone29.solver import AuditedDamBreak
from milestone27.solver import ThreeDDamBreak
from milestone28.solver import QuantumMacroDamBreak
from milestone27.run import initial_fraction
from milestone21.solver import hydrostatic
from milestone26.capture import derive,wall_metrics
from milestone26.export import write_series
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone27/results/gate'

def main():
    old_report=json.loads((BASE/'report.json').read_text());c=old_report['configuration'];shape=tuple(c['shape']);kw={k:c[k] for k in ('gravity','nu_liquid','sigma','xi','tau_phase')};kw['shape']=shape
    old=np.load(BASE/'fields.npz');reference={k:old[k] for k in old.files};old.close();N=int(c['steps']);steps=reference['steps'].tolist();snap_idx={t:i for i,t in enumerate(steps)}
    q=AuditedDamBreak(**kw,k=40);r=ThreeDDamBreak(**kw)
    a0=initial_fraction(shape,c['reservoir_width']);f,h=r.initialize(a0,hydrostatic(a0,r.mat(a0)[0],c['gravity']));bg=np.broadcast_to(a0.mean((1,2),keepdims=True),shape);q.set_hydrostatic_background(bg)
    mass0=float(h.sum());z,y,x=np.indices(shape,dtype=float);x+=.5;z+=.5
    rows=[];comp=[];fields={};wall=[];wa=[];start=time.monotonic()
    for t in range(N+1):
        # Collision evaluates the current state; reuse those exact outputs for diagnostics.
        if t<N:fn,hn=q.step(f,h,'gate');a,rho,mu,nu,p,u,*_=q.last_details
        else:a,rho,mu,nu,p,u,*_=q.decode(f,h)
        wet=a>=.5;inds=np.argwhere(wet);floor=np.argwhere(wet[0]);left=np.argwhere(wet[:,:,0]);speed=float(np.linalg.norm(u,axis=0).max());raw=h.sum(0)
        if t==0:p0=p[:,:,-1].copy()
        row=dict(step=t,t_star=float(t*np.sqrt(c['gravity']/c['H'])),front=int(inds[:,2].max()+1) if inds.size else 0,floor_width=int(np.ptp(floor[:,0])+1) if floor.size else 0,left_height=int(left[:,0].max()+1) if left.size else 0,com_x=float((a*x).sum()/a.sum()),com_z=float((a*z).sum()/a.sum()),max_speed=speed,raw_phase_relative_error=float(abs(h.sum()-mass0)/mass0),decoded_phase_relative_error=float(abs(a.sum()-mass0)/mass0),min_alpha=float(a.min()),max_alpha=float(a.max()),raw_min_alpha=float(raw.min()),raw_max_alpha=float(raw.max()),phase_bound_violations=int(((a< -1e-10)|(a>1+1e-10)).sum()),**wall_metrics(a,p,p0))
        if not np.isfinite(speed) or speed>.1 or row['phase_bound_violations']:raise RuntimeError(str(row))
        rows.append(row);wall.append(p[:,:,-1].copy());wa.append(a[:,:,-1].copy())
        if t in snap_idx:
            vals=derive(a,rho,mu,p,u);i=snap_idx[t];errors={'step':t}
            for k,v in vals.items():
                fields.setdefault(k,[]).append(v.copy());diff=v-reference[k][i];errors[k+'_rmse']=float(np.sqrt(np.mean(diff**2)));errors[k+'_maxabs']=float(np.max(abs(diff)))
            errors['wet_cell_disagreements']=int(np.count_nonzero(wet!=(reference['alpha'][i]>=.5)));comp.append(errors)
            print(t,'front',row['front'],'phase RMSE',errors['alpha_rmse'],'max velocity error',errors['velocity_maxabs'],'elapsed',round(time.monotonic()-start,1),flush=True)
        if t<N:f,h=fn,hn
    data={k:np.stack(v) for k,v in fields.items()};np.savez_compressed(OUT/'fields.npz',steps=steps,wall_pressure=np.stack(wall),wall_alpha=np.stack(wa),**data);np.savez_compressed(OUT/'final_populations.npz',f=f,h=h)
    for name,records in [('history',rows),('comparison',comp)]:
        with (OUT/(name+'.csv')).open('w',newline='') as fp:w=csv.DictWriter(fp,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    final=np.load(BASE/'final_populations.npz');rpt=dict(configuration=c,steps=N,macro_calls=q.macro_calls,elapsed_seconds=time.monotonic()-start,initial=rows[0],final=rows[-1],max_speed_all_steps=max(x['max_speed'] for x in rows),max_raw_phase_relative_error=max(x['raw_phase_relative_error'] for x in rows),max_decoded_phase_relative_error=max(x['decoded_phase_relative_error'] for x in rows),max_phase_bound_violations=max(x['phase_bound_violations'] for x in rows),max_snapshot_errors={k:max(x[k] for x in comp) for k in comp[0] if k!='step'},final_population_maxabs={k:float(np.max(abs(v-final[k]))) for k,v in [('f',f),('h',h)]},resources=q.circuit.resources(),comparison_scope='Same grid, initial conditions, parameters and saved M27 gate reference; all 1280 timesteps recomputed with M28 gate arithmetic and matching hydrostatic cache; no experimental validation.')
    (OUT/'report.json').write_text(json.dumps(rpt,indent=2)+'\n');print('DONE',rpt,flush=True)
    write_series(OUT,data,steps,c)
if __name__=='__main__':main()
