"""Full-link halfway bounce-back streaming (closed rectangular 4x4 lattice)."""
import numpy as np
import experiment as e

def opposite(v): return 3-v if v in (1,2) else v

def bounce_gates():
    # A swaps each interior link with its opposite-directed endpoint; R reverses
    # all valid directions. R A gives normal streaming inside and full reversal
    # at a wall. The phase bit is untouched. Invalid velocity codes are identity.
    gs=[]; qs=tuple(range(1,9))
    for y,x,vy,vx in np.ndindex((4,4,3,3)):
        xx=x+e.C[vx]; yy=y+e.C[vy]
        if not (0<=xx<4 and 0<=yy<4): continue
        a=e.idx2(x,y,vx,vy,0)//2;b=e.idx2(xx,yy,opposite(vx),opposite(vy),0)//2
        if a<b: gs+=e.transposition(a,b,qs)
    for vy,vx in np.ndindex((3,3)):
        a=vx+4*vy;b=opposite(vx)+4*opposite(vy)
        if a<b: gs+=e.transposition(a,b,(1,2,3,4))
    return gs

def reference(a):
    b=np.zeros_like(a)
    for y,x,vy,vx,p in np.ndindex((4,4,4,4,2)):
        j=e.idx2(x,y,vx,vy,p)
        if vx==3 or vy==3: b[j]=a[j];continue
        xx=x+e.C[vx];yy=y+e.C[vy]
        if 0<=xx<4 and 0<=yy<4: k=e.idx2(xx,yy,vx,vy,p)
        else: k=e.idx2(x,y,opposite(vx),opposite(vy),p)
        b[k]=a[j]
    return b

def wall_impulse(f):
    j=np.zeros(2)
    for y,x,vy,vx,p in np.ndindex(f.shape):
        xx=x+e.C[vx]; yy=y+e.C[vy]
        if not (0<=xx<4 and 0<=yy<4): j-=2*f[y,x,vy,vx,p]*np.array([e.C[vx],e.C[vy]])
    return j

def total_momentum(f):
    a=f.sum(-1); return np.array([(a*e.CX).sum(),(a*e.CY).sum()])
