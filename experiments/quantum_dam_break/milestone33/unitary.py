"""Orthogonal MRT basis change via pattern-controlled X, RY and phase gates."""
import numpy as np
from numba import njit

@njit(cache=True)
def execute(state,gates,inverse=False):
    out=state.copy()
    for k in range(len(gates)):
        typ,a,b,c,s=gates[len(gates)-1-k if inverse else k];a=int(a);b=int(b)
        if typ==0:
            for j in range(out.shape[1]):
                x=out[a,j];out[a,j]=out[b,j];out[b,j]=x
        elif typ==1:
            if inverse:s=-s
            for j in range(out.shape[1]):
                x=out[a,j];y=out[b,j];out[a,j]=c*x-s*y;out[b,j]=s*x+c*y
        else:
            for j in range(out.shape[1]):out[a,j]=-out[a,j]
    return out

class MomentUnitary:
    def __init__(self,M):
        M=np.asarray(M,float);self.q=len(M);self.qubits=(self.q-1).bit_length();self.dim=1<<self.qubits
        if M.shape!=(self.q,self.q) or not np.allclose(M@M.T,np.eye(self.q),atol=2e-14,rtol=0):raise ValueError('requires orthogonal square basis')
        A=M.copy();rots=[]
        for j in range(self.q):
            for i in range(self.q-1,j,-1):
                a,b=A[j,j],A[i,j]
                if abs(b)<1e-15:continue
                t=np.arctan2(b,a);c,s=np.cos(t),np.sin(t)
                x,y=A[j].copy(),A[i].copy();A[j]=c*x+s*y;A[i]=-s*x+c*y
                rots.append((j,i,t))
        if np.max(abs(A-np.diag(np.sign(np.diag(A)))))>2e-14:raise ValueError('Givens synthesis error')
        ops=[(2,i,i,0.,0.) for i in range(self.q) if A[i,i]<0]
        for a,b,t in reversed(rots):
            p=a;path=[];bits=[k for k in range(self.qubits) if (a^b)>>k&1]
            for k in bits[:-1]:
                n=p^(1<<k);path.append((0,p,n,0.,0.));p=n
            ops.extend(path);ops.append((1,p,b,np.cos(t),np.sin(t)));ops.extend(reversed(path))
        self.gates=np.array(ops,float).reshape(-1,5)
    def apply(self,state,inverse=False):
        x=np.asarray(state,dtype=complex if np.iscomplexobj(state) else float)
        if x.shape[0]!=self.dim or not np.isfinite(x).all():raise ValueError('invalid state')
        return execute(x.reshape(self.dim,-1),self.gates,inverse).reshape(x.shape)
    def transform(self,values,inverse=False):
        v=np.asarray(values);shape=v.shape
        if shape[0]!=self.q or not np.isfinite(v).all():raise ValueError('invalid populations')
        norm=float(np.linalg.norm(v.ravel()))
        if norm==0:return v.copy()
        x=np.zeros((self.dim,v.size//self.q),dtype=v.dtype if v.dtype.kind in 'fc' else float);x[:self.q]=v.reshape(self.q,-1)/norm
        y=self.apply(x,inverse)
        return (y[:self.q]*norm).reshape(shape)
    def resources(self):
        return dict(direction_qubits=self.qubits,MCX=int((self.gates[:,0]==0).sum()),MCRY=int((self.gates[:,0]==1).sum()),basis_phase=int((self.gates[:,0]==2).sum()),logical_pattern_gates=len(self.gates),max_controls=self.qubits-1)
    def qiskit(self,inverse=False):
        from qiskit import QuantumCircuit
        qc=QuantumCircuit(self.qubits)
        for typ,a,b,c,s in self.gates:
            a,b=int(a),int(b)
            if typ==2:
                zeros=[k for k in range(self.qubits) if not (a>>k&1)]
                for k in zeros:qc.x(k)
                qc.mcp(np.pi,list(range(self.qubits-1)),self.qubits-1)
                for k in zeros:qc.x(k)
            else:
                target=(a^b).bit_length()-1;controls=[k for k in range(self.qubits) if k!=target];zeros=[k for k in controls if not(a>>k&1)]
                for k in zeros:qc.x(k)
                if typ==0:qc.mcx(controls,target)
                else:qc.mcry(2*np.arctan2(s,c)*(-1 if a>>target&1 else 1),controls,target)
                for k in zeros:qc.x(k)
        return qc.inverse() if inverse else qc
