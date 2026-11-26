"""Standalone reversible clamped coordinate-address oracle for D3Q19.
Does not load any field values; not used in the M35 trajectory. Computational
basis inputs (x,y,z,i) are preserved. Output coordinate equals clip(x+c_i).
Power-of-two grid; extra sign bits remain zero so Circuit supports unsigned words.
"""
import numpy as np
from milestone28.arithmetic import Circuit
from milestone18.transport import C19

class NeighborAddress(Circuit):
    def __init__(self,shape=(16,16,32)):
        if len(shape)!=3 or any(n<2 or n&(n-1) for n in shape):raise ValueError('power-of-two z,y,x shape >=2')
        self.shape=tuple(shape);self.xyz=tuple(reversed(shape));widths=[n.bit_length()-1 for n in self.xyz]
        super().__init__([w+1 for w in widths]+[6],[w+1 for w in widths]);self.coords=[a[:-1] for a in self.ins[:3]];self.direction=self.ins[3][:5];out=[a[:-1] for a in self.outs]
        dirflag,wallflag,move=self.alloc(3);scratch=self.alloc(max(5,max(widths)+1)-2)
        def mcx(c,t):
            if not c:self.x(t)
            elif len(c)==1:self.cx(c[0],t)
            elif len(c)==2:self.ccx(c[0],c[1],t)
            else:
                start=len(self.g);self.ccx(c[0],c[1],scratch[0])
                for j in range(2,len(c)-1):self.ccx(c[j],scratch[j-2],scratch[j-1])
                g=self.g[start:].copy();self.ccx(c[-1],scratch[len(c)-3],t);self.g.extend(g[::-1])
        def equal(bits,v,t):
            neg=[q for j,q in enumerate(bits) if not (v>>j)&1]
            for q in neg:self.x(q)
            mcx(bits,t)
            for q in reversed(neg):self.x(q)
        for src,dst in zip(self.coords,out):
            for a,b in zip(src,dst):self.cx(a,b)
        for i,c in enumerate(C19.tolist()):
            if not any(c):continue
            equal(self.direction,i,dirflag)
            for d,sign in enumerate(c):
                if not sign:continue
                coord,dst=self.coords[d],out[d];wall=self.xyz[d]-1 if sign>0 else 0
                equal(coord,wall,wallflag);self.x(wallflag);self.ccx(dirflag,wallflag,move);self.x(wallflag)
                start=len(self.g)
                for j in reversed(range(1,len(dst))):mcx([move]+dst[:j],dst[j])
                self.cx(move,dst[0])
                if sign<0:self.g[start:]=self.g[start:][::-1]
                self.x(wallflag);self.ccx(dirflag,wallflag,move);self.x(wallflag);equal(coord,wall,wallflag)
            equal(self.direction,i,dirflag)
        self.finish()
    def domain(self,v):
        v=np.asarray(v)
        if v.ndim!=2 or v.shape[1]!=4 or not len(v) or not np.issubdtype(v.dtype,np.signedinteger):raise ValueError('four signed integer input columns')
        if np.any(v<0) or np.any(v[:,3]>=19) or np.any(v[:,:3]>=np.array(self.xyz)):raise ValueError('invalid grid address')
        return v.astype(np.int64,copy=False)
    def evaluate(self,v,verify=True):return super().evaluate(self.domain(v),verify)
    def reference(self,v):
        v=self.domain(v);return np.clip(v[:,:3]+C19[v[:,3]],0,np.array(self.xyz)-1)
