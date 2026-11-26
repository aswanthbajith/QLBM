"""Check replacement against M31 on real full-volume endpoint populations."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone30.run import config
from milestone31.solver import DerivedDamBreak
from milestone32.solver import ForceDamBreak
from milestone27.solver import ThreeDDamBreak
from milestone21.solver import C19,W19,CS2,weights,dot,hydrostatic
OUT=Path(__file__).parent/'results'
def main():
    c,_=config();shape=c['shape'];kw={k:c[k] for k in ('shape','gravity','nu_liquid','sigma','xi','tau_phase')};old=DerivedDamBreak(**kw);new=ForceDamBreak(**kw);r=ThreeDDamBreak(**kw)
    z,y,x=np.indices(shape,dtype=float);x+=.5;y+=.5;z+=.5
    a0=.5*(1-np.tanh(np.maximum.reduce([x-shape[2]*.33,z-shape[0]*.65,abs(y-shape[1]/2)-c['reservoir_width']/2])/1.5))
    f,h=r.initialize(a0,hydrostatic(a0,r.mat(a0)[0],c['gravity']))
    with np.load(OUT.parent.parent/'milestone31/results/gate_1/final_populations.npz') as final:states=[(0,f,h),(1280,final['f'],final['h'])]
    data=[]
    for t,f,h in states:
        o,_=old.decode_details(f,h);n,_=new.decode_details(f,h);src=weights(W19)*dot(C19,o[6])/CS2;ns=new.last_source;moment=np.einsum('id,izyx->dzyx',C19,ns)
        result=dict(step=t,cells=int(np.prod(shape)),acceleration_error=float(abs(o[6]-n[6]).max()),velocity_error=float(abs(o[5]-n[5]).max()),source_error=float(abs(src-ns).max()),source_zero_moment=float(abs(ns.sum(0)).max()),source_first_moment_error=float(abs(moment-n[6]).max()))
        assert max(result[k] for k in ('acceleration_error','velocity_error','source_error'))<1e-13;data.append(result)
    (OUT/'state_audit.json').write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(data,indent=2))
if __name__=='__main__':main()
