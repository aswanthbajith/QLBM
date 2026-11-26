"""Derived spatial fields from saved simulation snapshots, with full-baseline scales.
These are computed with the new reversible gate lists, not painted estimates.
Velocity-gradient norm here uses the saved final velocity, not the intermediate predictor.
"""
from pathlib import Path
import sys,argparse,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from matplotlib.colors import Normalize,TwoSlopeNorm
from milestone35.arithmetic import Stencil
from milestone21.solver import derivatives
from milestone27.render import SPECS,frame,limits,toimage
from milestone29.render import load
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone34/results/gate_1'
SPECS.update({'grad_alpha':('Phase gradient magnitude',r'$|\nabla\alpha|$ [lu$^{-1}$]','viridis','positive'),'lap_alpha':('Phase Laplacian',r'$\nabla^2\alpha$ [lu$^{-2}$]','RdBu_r','signed'),'grad_u':('Velocity gradient Frobenius norm',r'$\|\nabla\mathbf{u}\|_F$ [lu]','magma','positive')})

def main(prefix):
    path=OUT/('gate_1_prefix_128' if prefix else 'gate_1');tag='prefix_' if prefix else '';d=load(path/'fields.npz');r=load(BASE/'fields.npz');report=json.loads((path/'report.json').read_text());s=Stencil(48);g=Stencil(48,False)
    ga=[];la=[];gu=[]
    for a,u in zip(d['alpha'],d['velocity']):
        G,L=s.compute(a);U=np.stack([g.compute(v)[0] for v in u]);ga.append(G);la.append(L);gu.append(U)
    ga,la,gu=map(np.stack,(ga,la,gu));np.savez_compressed(path/'derivative_fields.npz',steps=d['steps'],grad_alpha=ga,lap_alpha=la,grad_u=gu)
    d.update(grad_alpha=np.linalg.norm(ga,axis=1),lap_alpha=la,grad_u=np.sqrt(np.sum(gu*gu,axis=(1,2))))
    G,L=zip(*(derivatives(a) for a in r['alpha']));r['grad_alpha']=np.linalg.norm(np.stack(G),axis=1);r['lap_alpha']=np.stack(L);r['grad_u']=np.stack([np.sqrt(sum(np.sum(derivatives(v)[0]**2,axis=0) for v in u)) for u in r['velocity']])
    for key in ('grad_alpha','lap_alpha','grad_u'):
        lo,hi=limits(key,np.concatenate((r[key],d[key])));norm=TwoSlopeNorm(0,vmin=lo,vmax=hi) if lo<0<hi else Normalize(lo,hi);ims=[]
        for i,t in enumerate(d['steps']):
            f=frame(d,key,i,norm,report);f.suptitle(f'M35 | {SPECS[key][0]} | step {int(t):04d}\n'+('Initial 128/1280 steps only · ' if prefix else '')+'Reversible gate arithmetic · matched M34 scale · hybrid simulation',fontsize=12,fontweight='bold');im=toimage(f);ims.append(im)
            if i in (0,len(d['steps'])//2,len(d['steps'])-1):im.save(OUT/f'{tag}{key}_step_{int(t):04d}.png')
        ims[0].save(OUT/f'{tag}{key}_multiangle.gif',save_all=True,append_images=ims[1:],duration=350 if prefix else 180,loop=0,optimize=True);print(key,len(ims),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',action='store_true');main(p.parse_args().prefix)
