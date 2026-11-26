"""M28 arithmetic hardening; no new physical operator or altered equations."""
import numpy as np
from milestone28.solver import QuantumMacroDamBreak
from milestone23.solver import FaceDamBreak
from milestone22.solver import BalancedDamBreak
from milestone21.solver import CS2,C19,W19,weights,dot,equilibrium,hydro_collision

class AuditedDamBreak(QuantumMacroDamBreak):
    """Match reference collision cache to quantum arithmetic in gate mode.
    Reference mode is truly the original classical arithmetic backend.
    The frozen hydrostatic reference still excludes capillarity.
    """
    def set_hydrostatic_background(self,a):
        f,h=super().set_hydrostatic_background(a)
        base=AuditedDamBreak(shape=self.shape,ratio=self.ratio,mu_ratio=self.mu_ratio,
            nu_liquid=self.nu_liquid,gravity=self.gravity,sigma=0.,xi=self.xi,
            tau_phase=self.tau_phase,face_pressure=self.face_pressure,viscous=self.viscous,k=self.k)
        self.reference_collision['gate']=self._collide_hydro(base,f,h,'gate')[0]
        return f,h
    def decode_details(self,f,h):
        details,P=super().decode_details(f,h)
        self.last_details=details
        return details,P
    @staticmethod
    def _collide_hydro(model,f,h,mode):
        if not isinstance(model,AuditedDamBreak):
            return BalancedDamBreak._collide_hydro(model,f,h,mode)
        if mode=='gate':
            return QuantumMacroDamBreak._collide_hydro(model,f,h,mode)
        a,rho,mu,nu,p,u,acc,grad=FaceDamBreak.decode(model,f,h)
        rates=np.ones((19,)+model.shape);rates[:4]=0;rates[5:10]=1/(.5+nu/CS2);rates[10:]=1.2
        eq=equilibrium(f.sum(0),u);src=weights(W19)*dot(C19,acc)/CS2
        return hydro_collision(f,eq,src,rates,mode),a,u,grad
