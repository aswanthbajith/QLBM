"""Independent physical benchmarks, distinct from gate/reference regression."""
from pathlib import Path
import sys,json,csv,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone30.channel import Channel,analytic
from milestone30.run import config
from milestone21.solver import C19,W19,CS2
from milestone19.collision import M19
from milestone27.solver import ThreeDDamBreak
OUT=Path(__file__).parent/'results'

def shear(n,nu):
    """Eigenvalue of exact Fourier-transformed linearized homogeneous D3Q19
    collide-stream map in the transverse shear (odd in cx) subspace."""
    k=2*np.pi/n;rates=np.ones(19);rates[:4]=0;rates[5:10]=1/(.5+nu/CS2);rates[10:]=1.2
    E=3*W19[:,None]*C19[:,0,None]*C19[:,0][None,:];L=np.eye(19)+M19.T@np.diag(rates)@M19@(E-np.eye(19))
    plus=np.flatnonzero(C19[:,0]==1);minus=np.array([np.flatnonzero(np.all(C19==v*np.array([-1,1,1]),axis=1))[0] for v in C19[plus]])
    A=L[np.ix_(plus,plus)]-L[np.ix_(plus,minus)];A=np.exp(-1j*k*C19[plus,2])[:,None]*A
    ev,vec=np.linalg.eig(A);i=np.argmax(abs(np.sum(vec,axis=0)));lam=ev[i];eff=-np.log(abs(lam))/k**2
    return dict(wavelength=n,nominal_nu=nu,effective_nu=float(eff),relative_error=float(abs(eff/nu-1)),eigenvalue_abs=float(abs(lam)),spectral_radius=float(max(abs(ev))))

def droplet(n,R,xi,steps=1280):
    c,_=config();s=ThreeDDamBreak(shape=(n,n,n),gravity=0,nu_liquid=c['nu_liquid'],sigma=c['sigma'],xi=xi,tau_phase=c['tau_phase'])
    z,y,x=np.indices(s.shape,dtype=float);r=np.sqrt((z+.5-n/2)**2+(y+.5-n/2)**2+(x+.5-n/2)**2)
    a=.5*(1-np.tanh(2*(r-R)/xi));f,h=s.initialize_gauge(a,np.zeros_like(a));m=a.sum();rows=[];status='completed'
    for t in range(steps+1):
        try:
            if t:f,h=s.step(f,h,'reference')
            if t%16:continue
            a,rho,mu,nu,p,u,*_=s.decode(f,h);re=(3*a.sum()/(4*np.pi))**(1/3);dp=float(p[r<R/2].mean()-p[r>R+xi].mean());target=2*s.sigma/re
            row=dict(step=t,equivalent_radius=float(re),pressure_jump=dp,laplace_target=float(target),relative_error=float(abs(dp/target-1)),max_speed=float(np.linalg.norm(u,axis=0).max()),phase_error=float(abs(a.sum()-m)/m));rows.append(row)
            if row['max_speed']>.1:status='speed guard exceeded';break
        except (ValueError,RuntimeError,FloatingPointError) as e:status=str(e);break
    tail=rows[-max(1,len(rows)//4):];target=rows[-1]['laplace_target'];avg=float(np.mean([q['pressure_jump'] for q in tail]));std=float(np.std([q['pressure_jump'] for q in tail]));rep=dict(grid=n,R=R,xi=xi,status=status,steps=rows[-1]['step'],final=rows[-1],tail_pressure_mean=avg,tail_pressure_std=std,tail_relative_error=float(abs(avg/target-1)),tail_relative_std=std/target,peak_speed=max(q['max_speed'] for q in rows),initial=rows[0])
    name=f'drop_{n}_{R}';np.savez_compressed(OUT/f'{name}.npz',alpha=a,p=p,u=u)
    with (OUT/f'{name}.csv').open('w') as fp:w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rep

def main():
    c,si=config();nu=c['nu_liquid'];g=1e-10;rows=[];profiles={}
    for n in (16,32,64):
        for width in (0,1.5,3):
            for variant in ('legacy','face_harmonic','face_arithmetic'):
                ch=Channel(n,width,nu=nu,g=g,variant=variant);f,u,res,r=ch.steady_linear();ref,stress=analytic(n,width,g,ch.ratio,ch.mu_ratio,ch.nu0)
                row=dict(n=n,width=width,variant=variant,relative_l2=float(np.linalg.norm(u-ref)/np.linalg.norm(ref)),peak_ratio=float(u.max()/ref.max()),linear_residual=res,spectral_radius=r)
                rows.append(row);key=f'{n}_{width}_{variant}';profiles[key]=np.stack((u,ref));print('channel',row,flush=True)
    np.savez_compressed(OUT/'channel_profiles.npz',**profiles)
    shear_rows=[dict(material=material,**shear(n,v)) for material,v in [('water',nu),('air',nu*(998/1.2)/(.001/.000018))] for n in (16,32,64,128)]
    drops=[]
    for n,R,xi in ((16,5,3),(24,8,3)):
        d=droplet(n,R,xi);drops.append(d);print('droplet',d,flush=True)
    (OUT/'physical_benchmarks.json').write_text(json.dumps(dict(channel=rows,shear=shear_rows,droplets=drops),indent=2)+'\n')
if __name__=='__main__':main()
