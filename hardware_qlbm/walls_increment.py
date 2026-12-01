"""Full-link halfway bounce-back streaming on a closed 4x4 lattice.

The legacy address transposition circuit is retained for resource comparison.
The factored circuit uses four clean work qubits and preserves the exact same
permutation, including identity on every invalid velocity code.
"""
import numpy as np
import experiment as e

def opposite(v): return 3-v if v in (1,2) else v

def legacy_bounce_gates():
    """Original all-address transposition synthesis (no scratch qubits)."""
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

def bounce_gates(ancilla_offset=9):
    """Factorized exact full-link bounce-back using four clean work qubits.

    System bits are the nine-bit layout in ``experiment.idx2``. The work bits
    hold invalid-direction, x-wall, y-wall, and any-wall flags. Wall flags are
    uncomputed before changing the system; the any-wall flag is cleared from
    the image-side inward-wall predicate after streaming. This keeps every
    work bit at zero for arbitrary superpositions.
    """
    lx,rx,ly,ry=1,2,3,4
    xlo,xhi,ylo,yhi=5,6,7,8
    invalid,hx,hy,hit=range(ancilla_offset,ancilla_offset+4)

    # invalid = (lx & rx) OR (ly & ry), using A XOR B XOR (A & B).
    invalid_g=[e.gate(invalid,(lx,rx)),e.gate(invalid,(ly,ry)),
                e.gate(invalid,(lx,rx,ly,ry))]

    def axis_flags(target, output=False):
        # Input flags identify directions pointing out of the box. Output
        # flags identify their bounced, inward-pointing images.
        low_x=(rx,lx) if output else (lx,rx)
        high_x=(lx,rx) if output else (rx,lx)
        low_y=(ry,ly) if output else (ly,ry)
        high_y=(ly,ry) if output else (ry,ly)
        return [
            e.gate(target,(invalid,*low_x,xlo,xhi),(0,1,0,0,0)),
            e.gate(target,(invalid,*high_x,xlo,xhi),(0,1,0,1,1)),
            e.gate(target,(invalid,*low_y,ylo,yhi),(0,1,0,0,0)),
            e.gate(target,(invalid,*high_y,ylo,yhi),(0,1,0,1,1)),
        ]

    def combine_wall_flags():
        # hit ^= hx OR hy, implemented as hx XOR hy XOR (hx AND hy).
        return [e.gate(hit,(hx,)),e.gate(hit,(hy,)),e.gate(hit,(hx,hy))]

    input_flags=axis_flags(hx,False)[:2]+axis_flags(hy,False)[2:]
    output_flags=axis_flags(hx,True)[:2]+axis_flags(hy,True)[2:]
    gs=list(invalid_g)
    gs+=input_flags+combine_wall_flags()+input_flags[::-1]

    # Move both coordinates only when the direction code is valid and no
    # component hits a wall. The underlying four-gate D1Q3 shift is unchanged.
    for pos,vel in (((xlo,xhi),(lx,rx)),((ylo,yhi),(ly,ry))):
        for target,controls,values,angle in e.periodic(pos,vel):
            gs.append(e.gate(target,controls+(invalid,hit),values+(0,0),angle))

    # On a full-link collision reverse both velocity components. A controlled
    # SWAP maps 01 <-> 10 and leaves rest/invalid codes unchanged.
    for a,b in ((lx,rx),(ly,ry)):
        gs += [e.gate(b,(a,)),e.gate(a,(hit,b)),e.gate(b,(a,))]

    # The wall-hit predicate is readable from the image state as an inward
    # direction at a wall. Use it to clear hit after the permutation.
    gs+=output_flags+combine_wall_flags()+output_flags[::-1]
    gs+=invalid_g[::-1]
    return gs

def verify_bounceback_permutation(ancilla_offset=9):
    """Check all 512 basis states and confirm the four work bits are clean."""
    if ancilla_offset!=9:
        raise ValueError('basis verifier expects work qubits immediately after the 9 system qubits')
    gs=bounce_gates(ancilla_offset); states=np.arange(512,dtype=np.int64)
    for target,controls,values,_ in gs:
        mask=np.ones(states.shape,dtype=bool)
        for q,value in zip(controls,values): mask &= ((states>>q)&1)==value
        states[mask]^=1<<target
    expected=np.empty(512,dtype=np.int64)
    for i in range(512):
        basis=np.zeros(512); basis[i]=1
        expected[i]=int(np.argmax(reference(basis)))
    if not np.array_equal(states&511,expected) or np.any(states>>9):
        raise AssertionError('factorized bounce-back differs from reference or leaves work bits dirty')
    return True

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
