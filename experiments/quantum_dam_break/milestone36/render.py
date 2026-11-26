"""M36 actual field visualization with matched M35 scale and times.
Prefix outputs are explicitly named and never overwrite full results.
"""
from pathlib import Path
import sys,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import Normalize,TwoSlopeNorm
from milestone27.render import SPECS,frame,limits,toimage
from milestone29 import render as matched
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone35/results/gate_1'

def render(key,prefix=False):
    path=OUT/('gate_1_prefix_128' if prefix else 'gate_1');tag='prefix_' if prefix else '';r=matched.load(BASE/'fields.npz');q=matched.load(path/'fields.npz');report=json.loads((path/'report.json').read_text());ix=np.searchsorted(r['steps'],q['steps']);assert np.array_equal(q['steps'],r['steps'][ix]);ims=[]
    # Arrow scaling follows the full baseline too (not the prefix peak).
    base_report=json.loads((BASE/'report.json').read_text());report['max_speed_all_steps']=max(report['max_speed_all_steps'],base_report['max_speed_all_steps'])
    if key=='phase_matched':
        rr={k:v[ix] for k,v in r.items()};name=tag+'phase_matched.gif'
        for i,t in enumerate(q['steps']):
            f=matched.phase_frame(rr,q,i)
            for ax in f.axes:ax.set_ylabel(ax.get_ylabel().replace('M27 baseline','M35 baseline').replace('M29 quantum arithmetic','M36 quantum interface polynomial'))
            f._suptitle.set_text(f'M35 vs M36 | timestep {t:04d} | '+('initial 128/1280 steps only' if prefix else 'full matched trajectory')+f'\nPhase-field RMSE={np.sqrt(np.mean((q["alpha"][i]-rr["alpha"][i])**2)):.3e}')
            im=toimage(f);ims.append(im)
            if i in (0,len(q['steps'])//2,len(q['steps'])-1):im.save(OUT/f'{tag}phase_matched_{int(t):04d}.png')
    else:
        def field(d):return d['velocity'][:,1] if key=='uy' else d[key]
        lo,hi=limits(key,np.concatenate([field(r),field(q)],axis=0));norm=TwoSlopeNorm(0,vmin=lo,vmax=hi) if lo<0<hi else Normalize(lo,hi);name=tag+key+'_multiangle.gif'
        for i,t in enumerate(q['steps']):
            f=frame(q,key,i,norm,report);f.suptitle(f'M36 | {SPECS[key][0]} | step {int(t):04d}\n'+('Initial 128/1280 steps only · ' if prefix else '')+'Matched M35 scale · nominal Re 98,847 · hybrid gate simulation · not experimentally validated',fontsize=12,fontweight='bold');im=toimage(f);ims.append(im)
            if i in (0,len(q['steps'])//2,len(q['steps'])-1):im.save(OUT/f'{tag}{key}_step_{int(t):04d}.png')
    ims[0].save(OUT/name,save_all=True,append_images=ims[1:],duration=350 if prefix else 180,loop=0,optimize=True);print('rendered',name,len(ims),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('key',nargs='?',choices=list(SPECS)+['phase_matched']);p.add_argument('--prefix',action='store_true');a=p.parse_args();keys=[a.key] if a.key else list(SPECS)+['phase_matched'];
    for k in keys:render(k,a.prefix)
