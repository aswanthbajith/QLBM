"""Matched M31/M32 visualization of actual 21 full-volume snapshots."""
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
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone31/results/gate_1'

def render(key):
    r=matched.load(BASE/'fields.npz');q=matched.load(OUT/'gate_1/fields.npz');report=json.loads((OUT/'gate_1/report.json').read_text());assert np.array_equal(q['steps'],r['steps']);ims=[]
    if key=='phase_matched':
        for i,t in enumerate(q['steps']):
            f=matched.phase_frame(r,q,i)
            for ax in f.axes:ax.set_ylabel(ax.get_ylabel().replace('M27 baseline','M31 baseline').replace('M29 quantum arithmetic','M32 quantum forcing'))
            im=toimage(f);ims.append(im)
            if i in (0,10,20):im.save(OUT/f'phase_matched_{int(t):04d}.png')
        name='phase_matched.gif'
    else:
        def field(x):return x['velocity'][:,1] if key=='uy' else x[key]
        lo,hi=limits(key,np.concatenate([field(r),field(q)],axis=0));norm=TwoSlopeNorm(0,vmin=lo,vmax=hi) if lo<0<hi else Normalize(lo,hi)
        for i,t in enumerate(q['steps']):
            f=frame(q,key,i,norm,report);f.suptitle(f'M32 | {SPECS[key][0]} | step {int(t):04d}\nMatched M31 scale · nominal Re 98,847 · quantum force arithmetic simulation · not experimentally validated',fontsize=12,fontweight='bold');im=toimage(f);ims.append(im)
            if i in (0,10,20):im.save(OUT/f'{key}_step_{int(t):04d}.png')
        name=key+'_multiangle.gif'
    ims[0].save(OUT/name,save_all=True,append_images=ims[1:],duration=180,loop=0,optimize=True);print('rendered',name,len(ims),flush=True)

def benchmark():
    r=matched.load(BASE/'fields.npz');q=matched.load(OUT/'gate_1/fields.npz');a=json.loads((OUT/'audit.json').read_text())['precision'];fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained');ks=[x['k'] for x in a]
    for key,label in [('max_corrected_velocity_error','Corrected velocity'),('max_source_error','Directional source')]:ax[0].semilogy(ks,[x[key] for x in a],'-o',label=label)
    ax[0].set(title='Precision selection',xlabel='Fractional bits',ylabel='Maximum absolute error [lu]');ax[0].legend()
    for key in ('alpha','velocity','pressure'):
        err=np.sqrt(np.mean((q[key]-r[key])**2,axis=tuple(range(1,q[key].ndim))));ax[1].semilogy(q['steps'],np.maximum(err,1e-18),label=key)
    ax[1].set(title='M32 vs M31 full trajectory',xlabel='Timestep',ylabel='RMSE [lu]');ax[1].legend()
    ax[2].plot(ks,[x['predictor_resources']['gates'] for x in a],'-o',label='Predictor');ax[2].plot(ks,[x['corrector_resources']['gates'] for x in a],'-o',label='Corrector + source');ax[2].set(title='Logical gate counts',xlabel='Fractional bits',ylabel='X/CX/CCX gates');ax[2].legend()
    for z in ax:z.grid(alpha=.2)
    fig.savefig(OUT/'benchmark.png',dpi=160);plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('key',nargs='?',choices=['phi','speed','jz','pressure','uy','rho','mu','dynamic_pressure','phase_matched','benchmark']);a=p.parse_args()
    if a.key=='benchmark':benchmark()
    elif a.key:render(a.key)
    else:
        for k in ('phi','speed','jz','pressure','uy','rho','mu','dynamic_pressure','phase_matched'):render(k)
        benchmark()
