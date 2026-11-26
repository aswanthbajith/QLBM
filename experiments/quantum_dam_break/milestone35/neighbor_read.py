"""Small-grid coherent bank-read demonstrator, separate from the production solver.
The field is an INPUT quantum register, not a classically compiled lookup table.
The oracle preserves address, direction, and all bank words; copies selected value
into a clean output (basis XOR semantics) and uncomputes address/scratch.
"""
import numpy as np
from milestone28.arithmetic import Circuit
from milestone35.neighbor_address import NeighborAddress

class NeighborRead(Circuit):
    def __init__(self,shape=(2,2,2),word_bits=8):
        if not 2<=word_bits<=50:raise ValueError('word bits 2..50')
        self.address=ad=NeighborAddress(shape);self.shape=ad.shape;self.word_bits=word_bits;self.cells=int(np.prod(shape))
        if self.cells>64:raise ValueError('small-grid demonstration only; resource estimate separately')
        super().__init__(list(ad.input_widths)+[word_bits]*self.cells,[word_bits]);target=self.outs[0];bank=self.ins[4:]
        addr=[self.alloc(w) for w in ad.output_widths];scratch=self.alloc(ad.nqubits-ad.inputs-ad.outputs);mapping=np.array(sum(self.ins[:4],[])+sum(addr,[])+scratch,np.int32);g=np.where(ad.gates>=0,mapping[np.maximum(ad.gates,0)],-1);comp=[tuple(map(int,x)) for x in g];self.g.extend(comp)
        bits=sum([x[:-1] for x in addr],[]);flag=self.alloc(1)[0];anc=self.alloc(max(0,len(bits)-2))
        def mcx(c,t):
            if len(c)==1:self.cx(c[0],t)
            elif len(c)==2:self.ccx(c[0],c[1],t)
            else:
                start=len(self.g);self.ccx(c[0],c[1],anc[0])
                for j in range(2,len(c)-1):self.ccx(c[j],anc[j-2],anc[j-1])
                part=self.g[start:].copy();self.ccx(c[-1],anc[len(c)-3],t);self.g.extend(part[::-1])
        for n,word in enumerate(bank):
            # x-fastest ordering matches the coordinate bit concatenation.
            neg=[b for j,b in enumerate(bits) if not (n>>j)&1]
            for b in neg:self.x(b)
            mcx(bits,flag)
            for a,b in zip(word,target):self.ccx(flag,a,b)
            mcx(bits,flag)
            for b in reversed(neg):self.x(b)
        self.g.extend(comp[::-1]);self.finish()
    def evaluate(self,v,verify=True):
        v=np.asarray(v)
        if v.ndim!=2 or v.shape[1]!=4+self.cells or not np.issubdtype(v.dtype,np.signedinteger):raise ValueError('address + bank words')
        self.address.domain(v[:,:4]);return super().evaluate(v,verify)
    def reference(self,v):
        v=np.asarray(v);a=self.address.reference(v[:,:4]);nz,ny,nx=self.shape;n=a[:,0]+nx*(a[:,1]+ny*a[:,2]);return v[np.arange(len(v)),4+n,None]
