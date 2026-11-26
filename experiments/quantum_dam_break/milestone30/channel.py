"""Frozen-interface layered Poiseuille diagnostic for D3Q19. Closed z walls,
periodic x/y, invariant along x/y (one cell each)."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from milestone21.solver import CS2,C19,W19,weights,dot,moment,equilibrium,hydro_collision,materials
from milestone23.solver import face_terms
from milestone18.transport import opposites
OPP=opposites(C19)
def stream(f):
    out=np.zeros_like(f)
    for i,(_,_,cz) in enumerate(C19):
        if cz==0:out[i]+=f[i]
        elif cz>0:out[i,1:]+=f[i,:-1];out[OPP[i],-1]+=f[i,-1]
        else:out[i,:-1]+=f[i,1:];out[OPP[i],0]+=f[i,0]
    return out

def analytic(n,width,g,ratio,mu_ratio,nu):
    z=np.linspace(0,n,65537);a=.5*(1-np.tanh((z-n/2)/width)) if width else (z<n/2).astype(float)
    rho,mu,_=materials(a,ratio,mu_ratio,nu)
    B=cumulative_trapezoid(rho*g,z,initial=0)
    C=np.trapz(B/mu,z)/np.trapz(1/mu,z)
    u=cumulative_trapezoid((C-B)/mu,z,initial=0)
    return np.interp(np.arange(n)+.5,z,u),np.interp(np.arange(n)+.5,z,C-B)

def face_div(u,k,mean='harmonic'):
    face=2*k[:-1]*k[1:]/(k[:-1]+k[1:]) if mean=='harmonic' else .5*(k[:-1]+k[1:])
    flux=np.r_[2*k[0]*u[0],face*np.diff(u),-2*k[-1]*u[-1]]
    return np.diff(flux)

class Channel:
    def __init__(self,n=32,width=1.5,ratio=998/1.2,mu_ratio=.001/.000018,nu=.04,g=1e-6,variant='legacy'):
        self.n=n;self.width=width;self.ratio=ratio;self.mu_ratio=mu_ratio;self.nu0=nu;self.g=g;self.variant=variant
        z=np.arange(n)+.5;self.a=(.5*(1-np.tanh((z-n/2)/width)) if width else (z<n/2).astype(float)).reshape(n,1,1)
        self.rho,self.mu,self.nu=materials(self.a,ratio,mu_ratio,nu)
        self.rates=np.ones((19,n,1,1));self.rates[:4]=0;self.rates[5:10]=1/(.5+self.nu/CS2);self.rates[10:]=1.2
        self.rg=face_terms(np.zeros_like(self.a),self.rho)[1][2,:,0,0]
    def force(self,j):
        pred=j+self.g/2
        if self.variant=='legacy':
            grad=(np.pad(pred,1,mode='edge')[2:]-np.pad(pred,1,mode='edge')[:-2])/2
            return self.g+self.nu[:,0,0]*grad*self.rg
        if self.variant in ('face_harmonic','face_arithmetic'):
            mean=self.variant.split('_')[1];rho=self.rho[:,0,0];mu=self.mu[:,0,0];nu=self.nu[:,0,0]
            return self.g+face_div(pred,mu,mean)/rho-face_div(pred,nu,mean)
        if self.variant=='none':return np.full(self.n,self.g)
        raise ValueError(self.variant)
    def step(self,f,mode='reference',linear=False):
        j=moment(C19,f)[0,:,0,0];acc=np.zeros((3,self.n,1,1));acc[0,:,0,0]=self.force(j);u=moment(C19,f)+acc/2
        if linear:eq=weights(W19)*(f.sum(0)+3*dot(C19,u))
        else:eq=equilibrium(f.sum(0),u)
        src=weights(W19)*dot(C19,acc)/CS2
        return stream(hydro_collision(f,eq,src,self.rates,mode))
    def steady_linear(self):
        plus=np.flatnonzero(C19[:,0]==1);minus=np.array([np.flatnonzero(np.all(C19==v*np.array([-1,1,1]),axis=1))[0] for v in C19[plus]])
        def pack(v):
            f=np.zeros((19,self.n,1,1));f[plus,:,0,0]=v.reshape(len(plus),self.n);f[minus,:,0,0]=-v.reshape(len(plus),self.n);return f
        def step(v):return self.step(pack(v),linear=True)[plus,:,0,0].ravel()
        N=len(plus)*self.n;zero=np.zeros(N);b=step(zero);A=np.column_stack([step(v)-b for v in np.eye(N)])
        v=np.linalg.solve(np.eye(N)-A,b);f=pack(v);j=moment(C19,f)[0,:,0,0];u=j+self.force(j)/2
        return f,u,float(np.max(abs(step(v)-v))),float(max(abs(np.linalg.eigvals(A))))
