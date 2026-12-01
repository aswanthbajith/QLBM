"""Standalone hardware-oriented QLBM prototype; no dependency on parent QLBM."""
import numpy as np
import json, math, argparse
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parent
C=np.array([0,-1,1,0])
# Little endian: phase q0, velocity q1,q2, position q3,q4.
# 2D: phase q0, vx q1,q2, vy q3,q4, x q5,q6, y q7,q8.
def idx1(x,v,p): return 8*x+2*v+p
def idx2(x,y,vx,vy,p): return 128*y+32*x+8*vy+2*vx+p

def gate(target, controls=(), values=(), angle=None):
    return (target,tuple(controls),tuple(values) if values else (1,)*len(controls),angle)
def indices(n,g):
    t,cs,vs,_=g; a=np.arange(1<<n); mask=(a&(1<<t))==0
    for c,v in zip(cs,vs): mask &= ((a>>c)&1)==v
    a=a[mask]; return a,a|(1<<t)
def apply(s,g):
    n=int(np.log2(s.shape[0])); a,b=indices(n,g); u=s[a].copy(); v=s[b].copy(); angle=g[3]
    if angle is None: s[a]=v; s[b]=u
    else:
        co,si=np.cos(angle/2),np.sin(angle/2); s[a]=co*u-si*v; s[b]=si*u+co*v
    return s

def evolve(s,gs):
    for g in gs: apply(s,g)
    return s

def reset_density(r,q):
    a=np.flatnonzero((np.arange(len(r))&(1<<q))==0); b=a|(1<<q)
    out=np.zeros_like(r); out[np.ix_(a,a)]=r[np.ix_(a,a)]+r[np.ix_(b,b)]; return out

def density_evolve(r,gs):
    for g in gs:
        if g[0]=='reset': r=reset_density(r,g[1])
        else: apply(r,g); apply(r.T,g)  # real gates U rho U^T
    return r

def prep(prob):
    """Positive amplitude preparation via a binary tree of uniformly controlled Ry.
    Gates use explicit open/closed controls. No opaque statevector initialization.
    """
    prob=np.asarray(prob,float); n=int(np.log2(len(prob)))
    assert len(prob)==1<<n and np.all(prob>=0) and np.isclose(prob.sum(),1)
    gs=[]
    for t in reversed(range(n)):
        for prefix in range(1<<(n-t-1)):
            lo=prefix<<(t+1); mid=lo+(1<<t); hi=mid+(1<<t)
            a,b=prob[lo:mid].sum(),prob[mid:hi].sum()
            if b<=0: continue
            theta=2*np.arctan2(np.sqrt(b),np.sqrt(a)); cs=tuple(range(t+1,n)); vs=tuple((prefix>>j)&1 for j in range(len(cs)))
            gs.append(gate(t,cs,vs,theta))
    return gs

def initial1(masses=(1.,1.),balanced=True):
    a=np.zeros(32)
    for x,v,p in [(0,2,0),(1,2,0),(2,1,1),(3,1,1)]: a[idx1(x,v,p)]=masses[p]/2
    return a, encode(a,balanced)
def encode(f,balanced):
    f=np.asarray(f,float); m=np.array([f[p::2].sum() for p in (0,1)])
    assert (f>=0).all() and m.sum()>0
    if not balanced: return f/m.sum()
    assert (m>0).all()
    a=f.copy()
    for p in (0,1): a[p::2]/=(2*m[p])
    return a

def decode(prob,m,balanced):
    a=np.array(prob,float,copy=True)
    if not balanced: return a*sum(m)
    for p in (0,1): a[p::2]*=2*m[p]
    return a

def periodic(x=(3,4),v=(1,2)):
    lo,hi=x; left,right=v
    # invalid 11: both shifts cancel exactly (but irrelevant for valid states)
    return [gate(hi,(lo,right)),gate(lo,(right,)),gate(lo,(left,)),gate(hi,(lo,left))]

def prep1():
    # exact equal phase-balanced initial state: H replaced by Ry(pi/2) on |0>.
    return [gate(0,angle=np.pi/2),gate(3,angle=np.pi/2),gate(2),gate(4,(0,)),gate(1,(0,)),gate(2,(0,))]

def reference1(a):
    b=np.zeros_like(a)
    for x in range(4):
        for v in range(4):
            for p in range(2): b[idx1((x+C[v])%4,v,p)]=a[idx1(x,v,p)]
    return b

def collision_gates():
    # Reset old direction then prepare phase-specific quantum coin. D1Q3 rest,left,right.
    gs=[('reset',1),('reset',2)]
    for p,w in enumerate(([2/3,1/6,1/6],[1/3,1/3,1/3])):
        gs += [gate(2,(0,),(p,),2*np.arcsin(np.sqrt(w[2]))),
               gate(1,(0,2),(p,0),2*np.arcsin(np.sqrt(w[1]/(w[0]+w[1]))))]
    return gs

def reference_collision(a):
    b=np.zeros_like(a)
    for x in range(4):
        for p,w in enumerate(([2/3,1/6,1/6],[1/3,1/3,1/3])):
            m=sum(a[idx1(x,v,p)] for v in range(4))
            for v in range(3): b[idx1(x,v,p)]=m*w[v]
    return b

def adjacent_swap(a,b,qs):
    d=(a^b).bit_length()-1
    assert a^b==1<<d
    cs=tuple(q for j,q in enumerate(qs) if j!=d); vs=tuple((a>>j)&1 for j in range(len(qs)) if j!=d)
    return gate(qs[d],cs,vs)
def transposition(a,b,qs):
    path=[a]
    for j in range(len(qs)):
        if ((a^b)>>j)&1: path.append(path[-1]^(1<<j))
    gs=[adjacent_swap(i,j,qs) for i,j in zip(path,path[1:])]
    return gs+gs[-2::-1]
def reflect_axis(pos,vel):
    # Convert one-hot directions to (sign,active), then reflect using an
    # eight-state ring index r=x for right, r=7-x for left. Increment r
    # conditional on active, undo the encoding. Rest/invalid are identity.
    lo,hi=pos; sign,active=vel
    return [gate(active,(sign,)),gate(lo,(sign,)),gate(hi,(sign,)),
            gate(sign,(active,lo,hi)),gate(hi,(active,lo)),gate(lo,(active,)),
            gate(lo,(sign,)),gate(hi,(sign,)),gate(active,(sign,))]
def stream2_gates(): return reflect_axis((5,6),(1,2))+reflect_axis((7,8),(3,4))
def reflect(x,v):
    y=x+C[v]
    return (x,3-v) if y<0 or y>=4 else (y,v)
def ref2(a):
    b=np.zeros_like(a)
    for y in range(4):
      for x in range(4):
       for vy in range(4):
        for vx in range(4):
         xx,vxx=reflect(x,vx); yy,vyy=reflect(y,vy)
         for p in range(2): b[idx2(xx,yy,vxx,vyy,p)]=a[idx2(x,y,vx,vy,p)]
    return b

def flatten(f):
    a=np.zeros(512)
    for y,x,vy,vx,p in np.ndindex(f.shape): a[idx2(x,y,vx,vy,p)]=f[y,x,vy,vx,p]
    return a

def unflatten(a):
    f=np.zeros((4,4,3,3,2))
    for y,x,vy,vx,p in np.ndindex(f.shape): f[y,x,vy,vx,p]=a[idx2(x,y,vx,vy,p)]
    return f

W=np.outer([2/3,1/6,1/6],[2/3,1/6,1/6]); CY,CX=np.meshgrid(C[:3],C[:3],indexing='ij')
def macro(f):
    r=f.sum(axis=(2,3)); rho=r.sum(axis=-1); a=r[:,:,0]/rho
    total=f.sum(axis=-1); ux=(total*CX).sum(axis=(2,3))/rho; uy=(total*CY).sum(axis=(2,3))/rho
    return r,rho,a,ux,uy

def feq(rho,ux,uy):
    cu=ux[:,:,None,None]*CX+uy[:,:,None,None]*CY; u2=ux**2+uy**2
    return rho[:,:,None,None]*W*(1+3*cu+4.5*cu**2-1.5*u2[:,:,None,None])
def collide2(f,beta=.55,g=.012):
    # Color-gradient-inspired BGK full relaxation + equilibrium-difference forcing + recoloring.
    # Relative body force downward on liquid component; no calibrated capillary term.
    r,rho,a,ux,uy=macro(f); total=feq(rho,ux,uy-g*a)
    phi=2*a-1; pad=np.pad(phi,1,mode='edge'); gx=(pad[1:-1,2:]-pad[1:-1,:-2])/2; gy=(pad[2:,1:-1]-pad[:-2,1:-1])/2
    norm=np.hypot(gx,gy); cos=np.zeros_like(total)
    for vy,vx in np.ndindex((3,3)):
        c=np.hypot(C[vx],C[vy]); den=c*norm
        np.divide(C[vx]*gx+C[vy]*gy,den,out=cos[:,:,vy,vx],where=den>1e-14)
    extra=beta*(rho*a*(1-a))[:,:,None,None]*W*cos
    liquid=a[:,:,None,None]*total+extra; gas=(1-a)[:,:,None,None]*total-extra
    out=np.stack([liquid,gas],axis=-1)
    if out.min() < -1e-12: raise ValueError(f'negative population {out.min()}')
    assert np.max(np.abs(out.sum(axis=(2,3))-r))<1e-12
    assert np.max(np.abs((out.sum(axis=-1)*CX).sum(axis=(2,3))-rho*ux))<1e-12
    assert np.max(np.abs((out.sum(axis=-1)*CY).sum(axis=(2,3))-rho*(uy-g*a)))<1e-12
    return np.maximum(out,0)
def initial2():
    r=np.zeros((4,4,2)); r[:,:,1]=1; r[:3,:2,1]=0; r[:3,:2,0]=1.1
    return r[:,:,None,None,:]*W[None,None,:,:,None]

def init_state(n,gs):
    a=np.zeros(1<<n); a[0]=1; return evolve(a,gs)
def stats(gs):
    counts=Counter('reset' if g[0]=='reset' else ('X' if g[3] is None else 'Ry')+f'_{len(g[1])}ctrl' for g in gs)
    return dict(counts)
def test_permutation(n,gs,ref):
    for j in range(1<<n):
        a=np.zeros(1<<n);a[j]=1
        np.testing.assert_array_equal(evolve(a.copy(),gs),ref(a))

def run(steps=12):
    out=ROOT/'results';out.mkdir(exist_ok=True)
    test_permutation(5,periodic(),reference1); test_permutation(9,stream2_gates(),ref2)
    f,p=initial1(); s=init_state(5,prep1()); np.testing.assert_allclose(s**2,p,atol=1e-14)
    hist=[]; a=p.copy()
    for t in range(4):
        np.testing.assert_allclose(s**2,a,atol=1e-14); hist.append(s**2); s=evolve(s,periodic()); a=reference1(a)
    np.save(out/'transport_probabilities.npy',hist)
    # Balanced density contrast, actual physical mass reconstructed from external scales.
    f,p=initial1((1000,1.2)); np.testing.assert_allclose(decode(init_state(5,prep1())**2,[1000,1.2],True),f,atol=1e-12)
    r=np.outer(init_state(5,prep1()),init_state(5,prep1())); a=p.copy(); diff=[]; err=0.
    for t in range(7):
        z=np.diag(r); err=max(err,float(np.max(np.abs(z-a)))); np.testing.assert_allclose(z,a,atol=1e-13); diff.append(z.copy())
        r=density_evolve(r,collision_gates()+periodic()); a=reference1(reference_collision(a))
    np.save(out/'diffusion_probabilities.npy',diff)
    # Independent reference evolves its own full field. Quantum path decodes actual gate-state probabilities.
    f=initial2(); fc=f.copy(); masses=f.sum(axis=(0,1,2,3)); frames=[]; pres=[]; maxerr=0; prepstats=[]
    for t in range(steps+1):
        np.testing.assert_allclose(f,fc,atol=1e-11); maxerr=max(maxerr,float(np.max(np.abs(f-fc))))
        rr,rho,a,ux,uy=macro(f); frames.append(f.copy());pres.append(np.stack([a,rho,rho/3,ux,uy]))
        np.testing.assert_allclose(f.sum(axis=(0,1,2,3)),masses,atol=1e-10)
        if t==steps: break
        post=flatten(collide2(f)); gs=prep(encode(post,True)); prepstats.append(stats(gs)); s=init_state(9,gs); np.testing.assert_allclose(s**2,encode(post,True),atol=1e-13)
        s=evolve(s,stream2_gates()); f=unflatten(decode(s**2,masses,True)); fc=unflatten(ref2(flatten(collide2(fc))))
    np.savez_compressed(out/'dam_break_proxy_fields.npz', populations=np.array(frames),fields=np.array(pres),names=['liquid_mass_fraction','density','isothermal_pressure','ux','uy'],time=np.arange(steps+1))
    report={'execution':'local NumPy gate and density-matrix simulation, NOT physical QPU','1d_streaming_basis_tests':32,'2d_streaming_basis_tests':512,'transport_steps':3,'diffusion_steps':6,'diffusion_max_probability_error':err,'dam_proxy_steps':steps,'dam_proxy_max_population_error':maxerr,'dam_phase_mass_initial':masses.tolist(),'dam_phase_mass_final':f.sum(axis=(0,1,2,3)).tolist(),'1d_prep_gates':stats(prep1()),'1d_stream_gates':stats(periodic()),'1d_collision_gates':stats(collision_gates()),'2d_stream_gates':stats(stream2_gates()),'2d_prep_gate_counts_per_step':prepstats,'qpu_job_id':None,'qpu_transpiled_metrics':None}
    (out/'validation.json').write_text(json.dumps(report,indent=2)); print(json.dumps({k:v for k,v in report.items() if k!='2d_prep_gate_counts_per_step'},indent=2))
    return report
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=12); run(ap.parse_args().steps)
