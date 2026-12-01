"""State-conditioned quantum redistribution for compact two-phase QLBM.
Classical nonlinear target -> stochastic local channel -> explicit unitary dilation.
No claim of a fixed nonlinear quantum map or physical QPU execution.
"""
from pathlib import Path
import json
import numpy as np
import experiment as e

ROOT=Path(__file__).resolve().parent
C=np.array([0.,-1.,1.]); W=np.array([2/3,1/6,1/6])

def bgk1(f, omega=(.7,.9), coupled=True):
    """f[x,v,p]. Isothermal binary mixture, not immiscible hydrodynamics.
    Weighted common velocity gives total momentum conservation for distinct omega.
    For uncoupled species each phase momentum is conserved.
    """
    f=np.asarray(f,float); w=np.asarray(omega,float)
    if f.ndim!=3 or f.shape[1:]!=(3,2) or not np.isfinite(f).all() or (f<0).any() or w.shape!=(2,) or not np.all((w>0)&(w<=1)):
        raise ValueError('nonnegative finite D1Q3 data and 0 < omega <= 1 required')
    rho=f.sum(1); j=np.einsum('xvp,v->xp',f,C)
    if coupled:
        num=(j*w).sum(1); den=(rho*w).sum(1)
        u=np.divide(num,den,out=np.zeros_like(num),where=den>0)[:,None]
    else: u=np.divide(j,rho,out=np.zeros_like(j),where=rho>0)
    cu=C[None,:,None]*u[:,None,:]
    eq=rho[:,None,:]*W[None,:,None]*(1+3*cu+4.5*cu**2-1.5*u[:,None,:]**2)
    out=(1-w)*f+w*eq
    if np.min(out)<-1e-13: raise ValueError('negative BGK target; outside supported regime')
    return np.maximum(out,0)

def bgk1_reference(f,omega,coupled):
    """Independent scalar formula (expanded equilibrium polynomials)."""
    out=np.zeros_like(f)
    for x in range(len(f)):
        m=[sum(f[x,:,p]) for p in (0,1)]
        j=[f[x,2,p]-f[x,1,p] for p in (0,1)]
        denom=sum(omega[p]*m[p] for p in (0,1))
        shared=sum(omega[p]*j[p] for p in (0,1))/denom if denom else 0.
        for p in (0,1):
            u=shared if coupled else j[p]/m[p] if m[p] else 0.
            q=m[p]*np.array([2/3-u*u,(1-3*u+3*u*u)/6,(1+3*u+3*u*u)/6])
            out[x,:,p]=f[x,:,p]+omega[p]*(q-f[x,:,p])
    return out

def flat1(f):
    a=np.zeros(32)
    for x,v,p in np.ndindex(f.shape): a[e.idx1(x,v,p)]=f[x,v,p]
    return a

def unflat1(a):
    return np.array([a[e.idx1(x,v,p)] for x,v,p in np.ndindex((4,3,2))]).reshape(4,3,2)

def transition(source,target):
    """Nonnegative column-stochastic redistribution, keep min(source,target) on diagonal.
    T[j,i] gives probability to move from direction i to j. Empty inputs stay put.
    """
    a=np.asarray(source,float); b=np.asarray(target,float)
    if a.shape!=b.shape or (a<0).any() or (b<0).any() or not np.isclose(a.sum(),b.sum(),rtol=1e-12,atol=1e-13): raise ValueError('incompatible masses')
    flows=np.diag(np.minimum(a,b)); excess=np.maximum(a-b,0); deficit=np.maximum(b-a,0)
    for i in range(len(a)):
        for j in range(len(a)):
            if i==j: continue
            d=min(excess[i],deficit[j]); flows[j,i]+=d; excess[i]-=d; deficit[j]-=d
    # Floating residuals should be negligible; renormalize each positive column
    # to guarantee a valid channel, even for very small input populations.
    T=np.eye(len(a))
    for i in range(len(a)):
        if a[i]>0:
            s=flows[:,i].sum()
            if s<=0: raise ValueError('lost source column')
            T[:,i]=flows[:,i]/s
    if not np.allclose(T@a,b,rtol=1e-11,atol=1e-12): raise ValueError('redistribution residual')
    return T

def dilation(source,target,n,dir_bits,groups):
    """Each group contains basis addresses sharing position and phase.
    Environment stores XOR change d of direction code. For each d the map on
    system addresses is a permutation; no probability interference on readout.
    Returns actual elementary controlled-Ry / X gate list, no opaque matrix gate.
    """
    k=len(dir_bits); gs=[]; anc=tuple(range(n,n+k)); sys=tuple(range(n))
    for addresses in groups:
        addresses=np.asarray(addresses,int); a=source[addresses]; b=target[addresses]
        T=transition(a,b)
        for i,addr in enumerate(addresses):
            dist=np.zeros(1<<k)
            for j,other in enumerate(addresses):
                change=sum((((addr^other)>>q)&1)<<z for z,q in enumerate(dir_bits))
                dist[change]+=T[j,i]
            # Ancilla conditional probability tree, controlled on original system address.
            bits=tuple((int(addr)>>q)&1 for q in sys)
            for t,cs,vs,angle in e.prep(dist):
                gs.append(e.gate(n+t,sys+tuple(n+c for c in cs),bits+vs,angle))
    for q,r in zip(dir_bits,anc): gs.append(e.gate(q,(r,)))
    return gs

def groups1(): return [[e.idx1(x,v,p) for v in range(3)] for x in range(4) for p in range(2)]
def groups2(): return [[e.idx2(x,y,vx,vy,p) for vy in range(3) for vx in range(3)] for y in range(4) for x in range(4) for p in range(2)]

def circuit(source,target,n,dir_bits,groups,stream=(),balanced=True):
    mass=np.array([source[p::2].sum() for p in (0,1)])
    prep=e.prep(e.encode(source,balanced)); col=dilation(source,target,n,dir_bits,groups)
    return prep,col,list(stream),mass

def simulate(source,target,n,dir_bits,groups,stream=(),balanced=True,extra_ancillas=0):
    prep,col,stream,mass=circuit(source,target,n,dir_bits,groups,stream,balanced)
    if not isinstance(extra_ancillas,int) or extra_ancillas<0:
        raise ValueError('extra_ancillas must be a nonnegative integer')
    total_qubits=n+len(dir_bits)+extra_ancillas
    s=e.init_state(total_qubits,prep+col+stream)
    prob=(abs(s.reshape(-1,1<<n))**2).sum(0)
    return e.decode(prob,mass,balanced), {'qubits':total_qubits,'system_qubits':n,'collision_ancillas':len(dir_bits),'extra_ancillas':extra_ancillas,'prep':len(prep),'collision':len(col),'stream':len(stream),'max_controls':max((len(g[1]) for g in prep+col+stream),default=0),'collision_gates':e.stats(col),'norm':float(prob.sum())}

def example(seed=17,ratio=10.):
    rng=np.random.default_rng(seed)
    rho=rng.uniform(.8,1.2,(4,2))*np.array([ratio,1.])
    # Near-equilibrium but distinct phase velocities and kinetic perturbations.
    f=rng.uniform(.8,1.2,(4,3,2))*W[None,:,None]
    f[:,1,0]*=.8;f[:,2,0]*=1.2;f[:,1,1]*=1.2;f[:,2,1]*=.8
    return f/f.sum(1,keepdims=True)*rho[:,None,:]

def moment(f): return np.einsum('xvp,v->xp',f,C)

def run():
    out=ROOT/'increment_results'/'collision_verified';out.mkdir(parents=True,exist_ok=True)
    report={'execution':'explicit NumPy controlled-Ry/X gate statevector; environment marginalized; no physical QPU', 'baseline':'recovered standalone prototype; c360674 not recovered','qpu_job_id':None,'qiskit_transpilation':None}
    maxerr=0.;masserr=0.;momerr=0.;referr=0.; metrics=[]; exch=[]; count=0
    for ratio in (1.,10.,100.,1000/1.2):
        for coupled in (False,True):
            for seed in range(16):
                f=example(seed,ratio); omega=(.45,.85); t=bgk1(f,omega,coupled); ref=bgk1_reference(f,omega,coupled)
                q,m=simulate(flat1(f),flat1(t),5,(1,2),groups1()); q=unflat1(q)
                np.testing.assert_allclose(q,ref,rtol=1e-11,atol=2e-12)
                np.testing.assert_allclose(q.sum(1),f.sum(1),rtol=1e-11,atol=2e-12)
                j=moment(q)-moment(f); invariant=j.sum(1) if coupled else j
                np.testing.assert_allclose(invariant,0,atol=2e-12)
                maxerr=max(maxerr,float(abs(q-ref).max())); referr=max(referr,float(abs(t-ref).max()));masserr=max(masserr,float(abs(q.sum(1)-f.sum(1)).max()));momerr=max(momerr,float(abs(invariant).max()));count+=1
                if coupled: exch.append(float(abs(j).max()))
                metrics.append(m)
    report['d1q3']={'cases':count,'density_ratios':[1,10,100,1000/1.2],'max_population_abs_error':maxerr,'max_scalar_reference_error':referr,'max_local_phase_mass_abs_error':masserr,'max_required_momentum_abs_error':momerr,'max_interphase_momentum_transfer':max(exch),'qubits':7,'max_prep_gates':max(m['prep'] for m in metrics),'max_collision_gates':max(m['collision'] for m in metrics),'max_controls':max(m['max_controls'] for m in metrics)}
    # Multi-step adaptive collision + quantum streaming. No direct classical overwrite of output.
    f=example(8,10.);ref=f.copy(); hist=[f.copy()]; err=0.
    for step in range(8):
        t=bgk1(f); q,_=simulate(flat1(f),flat1(t),5,(1,2),groups1(),e.periodic());f=unflat1(q)
        r=bgk1_reference(ref,(.7,.9),True); ref=np.stack([np.roll(r[:,v,:],int(C[v]),axis=0) for v in range(3)],axis=1)
        np.testing.assert_allclose(f,ref,rtol=1e-11,atol=2e-12);err=max(err,float(abs(f-ref).max()));hist.append(f.copy())
    np.save(out/'d1q3_collision_stream.npy',hist);report['d1q3']['adaptive_steps']=8;report['d1q3']['adaptive_max_error']=err
    # 2D: use recovered reduced model, but enact its local redistribution by a 13-qubit dilation.
    f=e.initial2(); ref=f.copy(); hist=[f.copy()]; resources=[];err=0.; conservation=0.
    masses=f.sum(axis=(0,1,2,3))
    for step in range(12):
        t=e.collide2(f); q,m=simulate(e.flatten(f),e.flatten(t),9,(1,2,3,4),groups2(),e.stream2_gates()); f=e.unflatten(q)
        ref=e.unflatten(e.ref2(e.flatten(e.collide2(ref))))
        np.testing.assert_allclose(f,ref,rtol=1e-10,atol=2e-12); err=max(err,float(abs(f-ref).max()));conservation=max(conservation,float(abs(f.sum(axis=(0,1,2,3))-masses).max()));hist.append(f.copy());resources.append(m)
    fields=[]
    for f in hist:
        r,rho,a,ux,uy=e.macro(f); fields.append(np.stack([r[:,:,0],r[:,:,1],a,rho,rho/3,ux,uy,np.hypot(ux,uy)]))
    np.savez_compressed(out/'dam_proxy_dilation_fields.npz',populations=hist,fields=fields,names=['liquid_density','gas_density','liquid_mass_fraction','density','isothermal_pressure','ux','uy','speed'],time=np.arange(len(hist)))
    report['d2q9_proxy']={'steps':12,'qubits':13,'max_population_abs_error':err,'max_phase_mass_abs_error':conservation,'per_step_resources':resources,'limitations':'same reduced model, specular walls, classical target/angles, exact simulator reconstruction per step; no capillary stress or physical benchmark'}
    (out/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps({**report,'d2q9_proxy':{k:v for k,v in report['d2q9_proxy'].items() if k!='per_step_resources'}},indent=2))
    return report
if __name__=='__main__': run()
