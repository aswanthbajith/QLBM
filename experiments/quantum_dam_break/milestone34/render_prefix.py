"""Clearly labelled, matched 128-step prefix views, not the full dam break."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from milestone29.render import phase_frame,load,toimage
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone33/results/gate_1'
q=load(OUT/'gate_1_prefix_128/fields.npz');r=load(BASE/'fields.npz');n=len(q['steps']);assert np.array_equal(q['steps'],r['steps'][:n]);r={k:v[:n] for k,v in r.items()};ims=[]
for i,t in enumerate(q['steps']):
    f=phase_frame(r,q,i)
    for ax in f.axes:ax.set_ylabel(ax.get_ylabel().replace('M27 baseline','M33 baseline').replace('M29 quantum arithmetic','M34 quantum equilibrium'))
    f._suptitle.set_text(f'Initial 128 of 1280 steps ONLY | step {t:04d}\nMatched phase-field view | RMSE={np.sqrt(np.mean((q["alpha"][i]-r["alpha"][i])**2)):.3e}');im=toimage(f);ims.append(im)
    if i==n-1:im.save(OUT/'prefix_phase_matched_0128.png')
ims[0].save(OUT/'prefix_phase_matched.gif',save_all=True,append_images=ims[1:],duration=400,loop=0,optimize=True)
