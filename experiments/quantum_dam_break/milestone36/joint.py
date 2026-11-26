"""Standalone fused stencil+polynomial arithmetic: no readout between blocks.
Host supplies 19 signed samples, not coherent field memory. The original
Laplacian integer numerator at scale 6*S is used directly (no rounding to S).
"""
import numpy as np
from milestone28.arithmetic import Circuit
from milestone35.arithmetic import Stencil
from milestone36.arithmetic import InterfacePolynomial
from milestone23.solver import neighbors

class JointInterface(Circuit):
    def __init__(self,k=48,xi=3.):
        self.stencil=s=Stencil(k);self.poly=p=InterfacePolynomial(k,xi,compact=True,lap_den=6);self.S=s.S
        super().__init__(s.input_widths,s.output_widths+p.output_widths)
        scratch=self.alloc(max(s.resources()['workspace'],p.resources()['workspace']))
        sm=np.array(list(range(s.inputs+s.outputs))+scratch[:s.resources()['workspace']],np.int32)
        pm=np.array(self.ins[0]+self.outs[3][:p.input_widths[1]]+sum(self.outs[4:],[])+scratch[:p.resources()['workspace']],np.int32)
        remap=lambda g,m:np.where(g>=0,m[np.maximum(g,0)],-1)
        self.gates=np.concatenate((remap(s.gates,sm),remap(p.gates,pm)));del self.g
    def domain(self,v):
        v=np.asarray(v);eps=max(1,int(np.ceil(1e-10*self.S)))
        if v.ndim!=2 or v.shape[1]!=19 or not len(v) or not np.issubdtype(v.dtype,np.signedinteger) or np.any(v<-eps) or np.any(v>self.S+eps):raise ValueError('phase samples outside validated domain')
        return v.astype(np.int64,copy=False)
    def evaluate(self,v,verify=True):return super().evaluate(self.domain(v),verify)
    def reference(self,v):
        v=self.domain(v);z=self.stencil.reference(v);p=self.poly.reference(np.column_stack((v[:,0],z[:,3])));return np.column_stack((z,p))
    def compute(self,a,sigma):
        a=np.asarray(a,float)
        if a.ndim!=3 or not np.isfinite(a).all() or np.any(a< -1e-10) or np.any(a>1+1e-10) or sigma<0 or not np.isfinite(sigma):raise ValueError('invalid inputs')
        v=np.rint(neighbors(a).reshape(19,-1).T*self.S).astype(np.int64);z=self.evaluate(v,False).T.reshape(7,*a.shape)
        return z[:3]/(12*self.S),z[3]/(6*self.S),z[6]*(sigma/(self.poly.den*self.S)),z[4]*(4/(float(self.poly.xi)*self.S))
