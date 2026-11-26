"""M35 physics unchanged; reversible chemical potential and sharpening coefficient."""
import numpy as np
from functools import lru_cache
from milestone34.solver import EquilibriumDamBreak
from milestone23.solver import FaceDamBreak,face_terms
from milestone21.solver import CS2
from milestone35.arithmetic import Stencil
from milestone36.arithmetic import InterfacePolynomial
from milestone27.solver import ThreeDDamBreak,FastClosedTransport
from milestone33.solver import phase
from milestone21.solver import weights,dot,W7
from milestone18.transport import C7,C19
from milestone20.limiter import limit
@lru_cache(maxsize=4)
def circuits(k):return Stencil(k),Stencil(k,False)
@lru_cache(maxsize=8)
def poly(k,xi):return InterfacePolynomial(k,xi)
class PolynomialDamBreak(EquilibriumDamBreak):
    def __init__(self,*args,stencil_k=48,poly_k=48,**kw):
        super().__init__(*args,**kw);self.stencil_k=stencil_k;self.stencil,self.gradient=circuits(stencil_k);self.poly_k=poly_k;self.poly=poly(poly_k,self.xi)
    def set_hydrostatic_background(self,a):
        f,h=FaceDamBreak.set_hydrostatic_background(self,a)
        base=PolynomialDamBreak(shape=self.shape,ratio=self.ratio,mu_ratio=self.mu_ratio,nu_liquid=self.nu_liquid,gravity=self.gravity,sigma=0.,xi=self.xi,tau_phase=self.tau_phase,face_pressure=self.face_pressure,viscous=self.viscous,k=self.k,force_k=self.force_k,eq_k=self.eq_k,stencil_k=self.stencil_k,poly_k=self.poly_k)
        self.reference_collision['gate']=self._collide_hydro(base,f,h,'gate')[0];return f,h
    def decode_details(self,f,h):
        self.macro_calls+=1
        vals=np.concatenate((f,h)).reshape(26,-1).T
        if not np.isfinite(vals).all() or np.max(abs(vals))>=4:raise ValueError('fixed-point population range')
        m=self.circuit.evaluate(np.rint(vals*self.S).astype(np.int64),verify=False)
        a,P,jx,jy,jz,rho,mu,p,nu,rate=(m.T/self.S).reshape(10,*self.shape);p=p/3
        j=np.stack([jx,jy,jz]);self.last_rate=rate
        if np.min(a)<-1e-10 or np.max(a)>1+1e-10 or np.min(rho)<=0 or np.min(mu)<=0 or np.min(nu)<=0 or np.min(rate)<=0 or np.max(rate)>=2:raise ValueError('inadmissible quantized materials')
        acc,rg=face_terms(P,rho)
        if not self.face_pressure:acc=CS2*self.gradient.compute(P)[0]-self.gradient.compute(p)[0]/rho
        if self.viscous=='original':rg=self.gradient.compute(rho)[0]/rho
        elif self.viscous=='none':rg=np.zeros_like(rg)
        elif self.viscous!='face':raise ValueError(self.viscous)
        grad,lap=self.stencil.compute(a);chem,self.last_sharpening=self.poly.compute(a,lap,self.sigma);self.last_chemical=chem
        acc+=chem*grad/rho
        acc,pred,_=self.predict.compute(j,acc)
        gu=np.stack([self.gradient.compute(ui)[0] for ui in pred]);visc=nu*np.einsum('ijzyx,jzyx->izyx',gu+gu.swapaxes(0,1),rg)
        acc,u,self.last_source=self.correct.compute(j,acc,visc)
        self.last_details=(a,rho,mu,nu,p,u,acc,grad)
        return self.last_details,P
    def phase_source(self,normal):
        return weights(W7)*dot(C7,normal)*self.last_sharpening
    def phase_source_from_field(self, alpha, gradient):
        magnitude = np.linalg.norm(gradient, axis=0)
        normal = np.divide(gradient, magnitude, out=np.zeros_like(gradient), where=magnitude > 1e-10)
        return self.phase_source(normal)

    def step(self,f,h,mode='gate',freeze=False):
        if mode!='gate':return ThreeDDamBreak.step(self,f,h,mode,freeze)
        ff,a,u,grad=self._collide_hydro(self,f,h,mode)
        if self.background is not None:ff=ff-self.reference_collision[mode]
        if not freeze:
            source=self.phase_source_from_field(a, grad)
            hh=phase(h,self.eq7.compute(a,u),source,np.array([0.]+[1/self.tau_phase]*6))
            hh=(limit(2*hh-weights(W7))[0]+weights(W7))/2
        else:hh=h.copy()
        if self.t is None:self.t=[FastClosedTransport(self.shape,c) for c in (C19,C7)]
        def stream(tr,v):
            state,norm=tr.encode(v);return (tr.apply(state,direct=True)*norm)[:v.size].real.reshape(v.shape)
        ff=stream(self.t[0],ff);hh=h.copy() if freeze else stream(self.t[1],hh)
        if self.background is not None:ff=ff+self.background[0]
        return ff,hh
