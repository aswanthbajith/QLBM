"""M36 polynomial arithmetic replay. Same M32 calibration and geometry."""
from pathlib import Path
import sys,json,csv,time,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone27.solver import ThreeDDamBreak
from milestone36.solver import PolynomialDamBreak
from milestone23.solver import FaceDamBreak
from milestone27.run import initial_fraction
from milestone21.solver import hydrostatic
from milestone25.scaling import si_mapping,nominal
from milestone26.capture import derive,wall_metrics
from milestone26.export import write_series
OUT=Path(__file__).parent/'results'

def config(refine=1.,H_m=.1):
    c=json.loads((OUT.parent.parent/'milestone29/results/report.json').read_text())['configuration'];c['shape']=tuple(int(n*refine) for n in c['shape']);c['H']*=refine;c['reservoir_width']*=refine;c['xi']*=refine
    c['gravity']/=refine;c['steps']=int(c['steps']*refine);c['tau_phase']=.5+(c['tau_phase']-.5)*refine
    si=si_mapping(c,H_m=H_m);c['nu_liquid']=si['target_nu_lu'];c['sigma']=si['target_sigma_lu'];c['refine']=refine
    return c,si_mapping(c,H_m=H_m)

def run(mode,refine=1.,H_m=.1,max_steps=None,solver_type=PolynomialDamBreak,output_root=OUT):
    c,si=config(refine,H_m);shape=c['shape'];kw={k:c[k] for k in ('shape','gravity','nu_liquid','sigma','xi','tau_phase')};r=ThreeDDamBreak(**kw);s=solver_type(**kw,k=40) if mode=='gate' else r
    z,y,x=np.indices(shape,dtype=float);x+=.5;y+=.5;z+=.5
    a0=.5*(1-np.tanh(np.maximum.reduce([x-shape[2]*.33,z-shape[0]*.65,abs(y-shape[1]/2)-c['reservoir_width']/2])/(1.5*refine)))
    f,h=r.initialize(a0,hydrostatic(a0,r.mat(a0)[0],c['gravity']));s.set_hydrostatic_background(np.broadcast_to(a0.mean((1,2),keepdims=True),shape));mass=h.sum();mass0=r.mat(a0)[0].sum()
    out=output_root/(f'{mode}_{refine:g}' if max_steps is None else f'{mode}_{refine:g}_prefix_{max_steps}');out.mkdir(parents=True,exist_ok=True);rows=[];fields={};steps=[];wall=[];wa=[];start=time.monotonic();status='completed';N=c['steps'] if max_steps is None else int(max_steps);stride=int(64*refine)
    if not 0<N<=c['steps']:raise ValueError('step limit outside configured duration')
    for t in range(N+1):
        try:
            if mode=='gate' and t<N:fn,hn=s.step(f,h,mode);a,rho,mu,nu,p,u,*_=s.last_details
            elif mode=='gate':(a,rho,mu,nu,p,u,*_),_=s.decode_details(f,h)
            else:a,rho,mu,nu,p,u,*_=s.decode(f,h)
            speed=float(np.linalg.norm(u,axis=0).max());raw=h.sum(0)
            wet=a>=.5;inds=np.argwhere(wet);floor=np.argwhere(wet[0]);left=np.argwhere(wet[:,:,0]);
            if t==0:p0=p[:,:,-1].copy()
            wall.append(p[:,:,-1].copy());wa.append(a[:,:,-1].copy());
            row=dict(step=t,t_star=float(t*np.sqrt(c['gravity']/c['H'])),time_s=t*si['dt_s'],front=float(inds[:,2].max()+1) if inds.size else 0.,floor_width=float(np.ptp(floor[:,0])+1) if floor.size else 0.,left_height=float(left[:,0].max()+1) if left.size else 0.,com_x=float((a*x).sum()/a.sum()),com_z=float((a*z).sum()/a.sum()),speed=speed,phase_relative_error=float(abs(h.sum()-mass)/mass),material_relative_error=float(abs(rho.sum()-mass0)/mass0),min_alpha=float(raw.min()),max_alpha=float(raw.max()),max_abs_uy=float(abs(u[1]).max()),**wall_metrics(a,p,p0));rows.append(row)
            if t%stride==0 or t==N:
                steps.append(t)
                for k,v in derive(a,rho,mu,p,u).items():fields.setdefault(k,[]).append(v.copy())
                print(mode,refine,t,'front',row['front'],'speed',speed,'elapsed',round(time.monotonic()-start,1),flush=True)
            if not np.isfinite(speed) or speed>.1:status='speed guard exceeded';break
            if t<N:
                if mode=='gate':f,h=fn,hn
                else:f,h=s.step(f,h,mode)
        except (ValueError,RuntimeError,FloatingPointError) as e:status=str(e);break
    if max_steps is not None and N<c['steps'] and status=='completed':status='prefix_completed'
    data={k:np.stack(v) for k,v in fields.items()};wall=np.stack(wall);wa=np.stack(wa);np.savez_compressed(out/'fields.npz',steps=steps,wall_pressure=wall,wall_alpha=wa,**data);np.savez_compressed(out/'final_populations.npz',f=f,h=h)
    with (out/'history.csv').open('w',newline='') as fp:w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    contact=np.flatnonzero(wa.max((1,2))>=.5);peak=np.unravel_index(np.argmax(wall),wall.shape)
    report=dict(configuration=c,SI=si,nominal=nominal(c),mode=mode,status=status,steps=rows[-1]['step'],initial=rows[0],final=rows[-1],max_speed_all_steps=max(q['speed'] for q in rows),max_phase_relative_error=max(q['phase_relative_error'] for q in rows),max_material_relative_error=max(q['material_relative_error'] for q in rows),min_alpha=min(q['min_alpha'] for q in rows),max_alpha=max(q['max_alpha'] for q in rows),first_wall_wetting_step=int(contact[0]) if len(contact) else None,peak_wall_pressure=float(wall[peak]),peak_wall_pressure_index=list(map(int,peak)),elapsed_seconds=time.monotonic()-start,pressure_definition='Cell-centred gauge pressure, not validated wall traction')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('DONE',mode,refine,status,rows[-1],flush=True)
    if mode=='gate':write_series(out,data,steps,c)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['gate','reference']);p.add_argument('--refine',type=float,default=1.);p.add_argument('--height',type=float,default=.1);p.add_argument('--max-steps',type=int);a=p.parse_args();run(a.mode,a.refine,a.height,a.max_steps)
