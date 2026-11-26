"""Opt-in M31 extension. Quantum arithmetic for gravity, both half-force
velocity updates, viscous acceleration summation and directional source.
Spatial stencils and capillary/viscous force evaluation remain classical.
"""
import numpy as np
from milestone31.solver import DerivedDamBreak
from milestone23.solver import FaceDamBreak,face_terms
from milestone21.solver import CS2,C19,W19,weights,dot,derivatives,equilibrium,hydro_collision
from milestone32.arithmetic import Force
class ForceDamBreak(DerivedDamBreak):
    def __init__(self,*args,force_k=48,**kw):
        super().__init__(*args,**kw);self.force_k=force_k;self.predict=Force(force_k,self.gravity);self.correct=Force(force_k)
    def set_hydrostatic_background(self,a):
        f,h=FaceDamBreak.set_hydrostatic_background(self,a)
        base=ForceDamBreak(shape=self.shape,ratio=self.ratio,mu_ratio=self.mu_ratio,nu_liquid=self.nu_liquid,gravity=self.gravity,sigma=0.,xi=self.xi,tau_phase=self.tau_phase,face_pressure=self.face_pressure,viscous=self.viscous,k=self.k,force_k=self.force_k)
        self.reference_collision['gate']=self._collide_hydro(base,f,h,'gate')[0]
        return f,h
    def decode_details(self,f,h):
        self.macro_calls+=1
        vals=np.concatenate((f,h)).reshape(26,-1).T
        if not np.isfinite(vals).all() or np.max(abs(vals))>=4:raise ValueError('fixed-point population range')
        m=self.circuit.evaluate(np.rint(vals*self.S).astype(np.int64),verify=False)
        a,P,jx,jy,jz,rho,mu,p,nu,rate=(m.T/self.S).reshape(10,*self.shape);p=p/3
        j=np.stack([jx,jy,jz]);self.last_rate=rate
        if np.min(a)<-1e-10 or np.max(a)>1+1e-10 or np.min(rho)<=0 or np.min(mu)<=0 or np.min(nu)<=0 or np.min(rate)<=0 or np.max(rate)>=2:raise ValueError('inadmissible quantized materials')
        acc,rg=face_terms(P,rho)
        if not self.face_pressure:acc=CS2*derivatives(P)[0]-derivatives(p)[0]/rho
        if self.viscous=='original':rg=derivatives(rho)[0]/rho
        elif self.viscous=='none':rg=np.zeros_like(rg)
        elif self.viscous!='face':raise ValueError(self.viscous)
        grad,lap=derivatives(a);chem=48*self.sigma/self.xi*a*(a-1)*(a-.5)-1.5*self.sigma*self.xi*lap
        acc+=chem*grad/rho
        acc,pred,_=self.predict.compute(j,acc)
        gu=np.stack([derivatives(ui)[0] for ui in pred]);visc=nu*np.einsum('ijzyx,jzyx->izyx',gu+gu.swapaxes(0,1),rg)
        acc,u,self.last_source=self.correct.compute(j,acc,visc)
        self.last_details=(a,rho,mu,nu,p,u,acc,grad)
        return self.last_details,P
    @staticmethod
    def _collide_hydro(model,f,h,mode):
        if not isinstance(model,ForceDamBreak) or mode!='gate':return DerivedDamBreak._collide_hydro(model,f,h,mode)
        (a,rho,mu,nu,p,u,acc,grad),P=model.decode_details(f,h)
        rates=np.ones((19,)+model.shape);rates[:4]=0;rates[5:10]=model.last_rate;rates[10:]=1.2
        return hydro_collision(f,equilibrium(P,u),model.last_source,rates,mode),a,u,grad
