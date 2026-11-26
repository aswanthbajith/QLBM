"""Matched M32/M33 visualization of actual 21 full-volume snapshots."""
from pathlib import Path
import sys,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm
from milestone27.render import SPECS,frame,limits,toimage
from milestone29 import render as matched
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone32/results/gate_1'

def render(key):
    r=matched.load(BASE/'fields.npz');q=matched.load(OUT/'gate_1/fields.npz');report=json.loads((OUT/'gate_1/report.json').read_text());assert np.array_equal(q['steps'],r['steps']);ims=[]
    if key=='phase_matched':
        for i,t in enumerate(q['steps']):
            f=matched.phase_frame(r,q,i)
            for ax in f.axes:ax.set_ylabel(ax.get_ylabel().replace('M27 baseline','M32 baseline').replace('M29 quantum arithmetic','M33 quantum MRT basis'))
            im=toimage(f);ims.append(im)
            if i in (0,10,20):im.save(OUT/f'phase_matched_{int(t):04d}.png')
        name='phase_matched.gif'
    else:
        def field(x):return x['velocity'][:,1] if key=='uy' else x[key]
        lo,hi=limits(key,np.concatenate([field(r),field(q)],axis=0));norm=TwoSlopeNorm(0,vmin=lo,vmax=hi) if lo<0<hi else Normalize(lo,hi)
        for i,t in enumerate(q['steps']):
            f=frame(q,key,i,norm,report);f.suptitle(f'M33 | {SPECS[key][0]} | step {int(t):04d}\nMatched M32 scale · nominal Re 98,847 · quantum MRT basis circuit simulation · not experimentally validated',fontsize=12,fontweight='bold');im=toimage(f);ims.append(im)
            if i in (0,10,20):im.save(OUT/f'{key}_step_{int(t):04d}.png')
        name=key+'_multiangle.gif'
    ims[0].save(OUT/name,save_all=True,append_images=ims[1:],duration=180,loop=0,optimize=True);print('rendered',name,len(ims),flush=True)

def benchmark():
    r=matched.load(BASE/'fields.npz');q=matched.load(OUT/'gate_1/fields.npz');a=json.loads((OUT/'audit.json').read_text());fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for key,label in [('basis_maxabs','Basis'),('inverse_maxabs','Inverse'),('actual_population_forward_maxabs','Actual population')]:ax[0].bar(np.arange(2)+(['basis_maxabs','inverse_maxabs','actual_population_forward_maxabs'].index(key)-1)*.24,[max(a[k][key],1e-18) for k in a],width=.23,label=label)
    ax[0].set_xticks([0,1],list(a));ax[0].set_yscale('log');ax[0].set(title='Unitary transform accuracy',ylabel='Maximum absolute error');ax[0].legend(fontsize=8)
    for key in ('alpha','velocity','pressure'):
        err=np.sqrt(np.mean((q[key]-r[key])**2,axis=tuple(range(1,q[key].ndim))));ax[1].semilogy(q['steps'],np.maximum(err,1e-18),label=key)
    ax[1].set(title='M33 vs M32 trajectory',xlabel='Timestep',ylabel='RMSE [lu]');ax[1].legend()
    bot=np.zeros(2)
    for key in ('MCX','MCRY','basis_phase'):
        y=np.array([a[k]['resources'][key] for k in a]);ax[2].bar(list(a),y,bottom=bot,label=key);bot+=y
    ax[2].set(title='Pattern-controlled logical gates',ylabel='Count per transform');ax[2].legend()
    for z in ax:z.grid(alpha=.2)
    fig.savefig(OUT/'benchmark.png',dpi=160);plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('key',nargs='?',choices=['phi','speed','jz','pressure','uy','rho','mu','dynamic_pressure','phase_matched','benchmark']);a=p.parse_args()
    if a.key=='benchmark':benchmark()
    elif a.key:render(a.key)
    else:
        for k in ('phi','speed','jz','pressure','uy','rho','mu','dynamic_pressure','phase_matched'):render(k)
        benchmark()
