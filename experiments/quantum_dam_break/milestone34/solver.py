"""Opt-in equilibrium arithmetic candidate, same M33 physics and other stages."""
import numpy as np
from milestone33.solver import MomentDamBreak,hydro,phase
from milestone23.solver import FaceDamBreak
from milestone27.solver import ThreeDDamBreak,FastClosedTransport
from milestone21.solver import weights,dot,W7
from milestone18.transport import C7,C19
from milestone20.limiter import limit
from milestone34.arithmetic import Equilibrium
from functools import lru_cache
@lru_cache(maxsize=4)
def circuits(k):return Equilibrium(k),Equilibrium(k,True)
class EquilibriumDamBreak(MomentDamBreak):
    def __init__(self,*args,eq_k=40,**kw):
        super().__init__(*args,**kw);self.eq_k=eq_k;self.eq19,self.eq7=circuits(eq_k)
    def set_hydrostatic_background(self,a):
        f,h=FaceDamBreak.set_hydrostatic_background(self,a)
        base=EquilibriumDamBreak(shape=self.shape,ratio=self.ratio,mu_ratio=self.mu_ratio,nu_liquid=self.nu_liquid,gravity=self.gravity,sigma=0.,xi=self.xi,tau_phase=self.tau_phase,face_pressure=self.face_pressure,viscous=self.viscous,k=self.k,force_k=self.force_k,eq_k=self.eq_k)
        self.reference_collision['gate']=self._collide_hydro(base,f,h,'gate')[0];return f,h
    @staticmethod
    def _collide_hydro(model,f,h,mode):
        if not isinstance(model,EquilibriumDamBreak) or mode!='gate':return MomentDamBreak._collide_hydro(model,f,h,mode)
        (a,rho,mu,nu,p,u,acc,grad),P=model.decode_details(f,h)
        rates=np.ones((19,)+model.shape);rates[:4]=0;rates[5:10]=model.last_rate;rates[10:]=1.2
        return hydro(f,model.eq19.compute(P,u),model.last_source,rates),a,u,grad
    def step(self,f,h,mode='gate',freeze=False):
        if mode!='gate':return ThreeDDamBreak.step(self,f,h,mode,freeze)
        ff,a,u,grad=self._collide_hydro(self,f,h,mode)
        if self.background is not None:ff=ff-self.reference_collision[mode]
        if not freeze:
            mag=np.linalg.norm(grad,axis=0);normal=np.divide(grad,mag,out=np.zeros_like(grad),where=mag>1e-10)
            source=weights(W7)*dot(C7,normal)*4*a*(1-a)/self.xi
            hh=phase(h,self.eq7.compute(a,u),source,np.array([0.]+[1/self.tau_phase]*6))
            hh=(limit(2*hh-weights(W7))[0]+weights(W7))/2
        else:hh=h.copy()
        if self.t is None:self.t=[FastClosedTransport(self.shape,c) for c in (C19,C7)]
        def stream(tr,v):
            state,norm=tr.encode(v);return (tr.apply(state,direct=True)*norm)[:v.size].real.reshape(v.shape)
        ff=stream(self.t[0],ff);hh=h.copy() if freeze else stream(self.t[1],hh)
        if self.background is not None:ff=ff+self.background[0]
        return ff,hh
