"""Reversible signed product and positive restoring division for M30 materials.
CDKM adders, compute-copy-uncompute; mixed scale pressure ticks p*3*S.
The divider is specialized to the calibrated positive material domain, not a general divider.
"""
import numpy as np
from milestone28.arithmetic import Circuit, JointMacros

class Derived(Circuit):
    def __init__(self,k):
        if not 24<=k<=48: raise ValueError('precision 24..48')
        self.k=k;self.S=1<<k;w=k+3;pw=k+8
        # P,rho,mu -> p*3*S,nu*S,rate*S. Small positive mu and nu at M30 calibration.
        super().__init__([pw,w,w],[pw,w,w]);P,R,M=self.ins
        mb=k-17; rb=k+1; qb=k-13; db=k-9
        self.mb=mb; self.rb=rb;self.qb=qb;self.db=db
        W=2*k+12
        acc=self.alloc(W);tmp=self.alloc(W);den=self.alloc(rb+4);num=self.alloc(mb+4);quot=self.alloc(db);carry=self.alloc(1)[0]
        # add masked, zero-extended source into destination. For pressure product sign extend P.
        def add(src,dst,ctrl=None,sub=False,signed=False):
            pairs=list(zip((src+[src[-1]]*(len(dst)-len(src)) if signed else src)[:len(dst)],tmp))
            for a,b in pairs:
                if ctrl is None:self.cx(a,b)
                else:self.ccx(ctrl,a,b)
            self.add(tmp[:len(dst)],dst,carry,subtract=sub)
            for a,b in reversed(pairs):
                if ctrl is None:self.cx(a,b)
                else:self.ccx(ctrl,a,b)
        def copy_reverse(start,dst,src):
            comp=self.g[start:].copy()
            for a,b in zip(src,dst):self.cx(a,b)
            self.g.extend(comp[::-1])
        # Signed P times positive rho; round product/S (ties +infinity). p=ticks/(3*S).
        start=len(self.g);self.const(self.S//2,acc)
        for j,a in enumerate(R[:rb]):add(P,acc[j:],a,signed=True)
        copy_reverse(start,self.outs[0],acc[k:k+pw])
        # Positive rounded division, using shifted subtract and controlled restore.
        # Returns scratch quotient; each restoring decision is kept reversibly.
        def divide(n,d,qbits):
            width=max(len(n)+k,len(d)+qbits)+1
            rem=acc[:width]
            for a,b in zip(n,rem[k:]):self.cx(a,b)
            add(d[1:],rem) # floor(d/2), exact nearest ties up
            for j in range(qbits-1,-1,-1):
                a=rem[j:];add(d,a,sub=True)
                self.cx(a[-1],quot[j]) # 1 means subtraction negative
                add(d,a,quot[j]);self.x(quot[j])
            return quot[:qbits]
        start=len(self.g);q=divide(M[:mb],R[:rb],qb)
        copy_reverse(start,self.outs[1],q)
        # s=2rho/(rho+6mu)=2-12mu/(rho+6mu). Round small deficit, exact nearest
        # (ties in the deficit toward +infinity, hence rate ties downward).
        start=len(self.g)
        for a,b in zip(R[:rb],den):self.cx(a,b)
        add(M[:mb],den[1:]);add(M[:mb],den[2:])
        add(M[:mb],num[2:]);add(M[:mb],num[3:])
        q=divide(num,den,db)
        # rem no longer needed for forward calculation; use a dedicated register for rate.
        rate=self.alloc(w);self.const(2*self.S,rate);add(q,rate,sub=True)
        copy_reverse(start,self.outs[2],rate)
        self.finish()
    def check_domain(self,v):
        v=np.asarray(v)
        if v.ndim!=2 or v.shape[1]!=3 or not len(v):raise ValueError('input shape')
        if np.any(v[:,1]<=0) or np.any(v[:,1]>=1<<self.rb) or np.any(v[:,2]<=0) or np.any(v[:,2]>=1<<self.mb):raise ValueError('calibrated material range')
        for p,r,m in v.tolist():
            lim=1<<(self.output_widths[0]-1);pr=p*r+self.S//2
            if not -lim*self.S<=pr<lim*self.S:raise ValueError('pressure output range')
            if m*self.S+r//2>=r*(1<<self.qb) or 12*m*self.S+(r+6*m)//2>=(r+6*m)*(1<<self.db):raise ValueError('quotient range')
    def evaluate(self,values,verify=True):
        self.check_domain(values);return super().evaluate(values,verify)
    def reference(self,values):
        self.check_domain(values);S=self.S
        return np.asarray([((p*r+S//2)//S,(m*S+r//2)//r,2*S-(12*m*S+(r+6*m)//2)//(r+6*m)) for p,r,m in np.asarray(values).tolist()],np.int64)

class JointDerived(Circuit):
    """One gate schedule, no intermediate decoding between macros and derived fields."""
    def __init__(self,k,ratio,mu_ratio,nu_liquid):
        self.k=k;self.S=1<<k;self.macros=JointMacros(k,ratio,mu_ratio,nu_liquid);self.derived=Derived(k)
        m,d=self.macros,self.derived
        super().__init__(m.input_widths,m.output_widths+d.output_widths)
        scratch=self.alloc(max(m.resources()['workspace'],d.resources()['workspace']))
        mm=np.array(list(range(m.inputs+m.outputs))+scratch[:m.resources()['workspace']],np.int32)
        dm=np.array(self.outs[1]+self.outs[5]+self.outs[6]+sum(self.outs[7:],[])+scratch[:d.resources()['workspace']],np.int32)
        def remap(g,mp):return np.where(g>=0,mp[np.maximum(g,0)],-1)
        self.gates=np.concatenate((remap(m.gates,mm),remap(d.gates,dm)));del self.g
    def evaluate(self,values,verify=True):
        out=super().evaluate(values,verify)
        # Host checks only: no physical output calculated from the reference here.
        if np.any(out[:,0]<-1e-10*self.S) or np.any(out[:,0]>self.S*(1+1e-10)):raise ValueError('phase outside range')
        self.derived.check_domain(out[:,[1,5,6]])
        return out
