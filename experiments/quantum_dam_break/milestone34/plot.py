"""Precision and matched trajectory plot for verified run, or prefix only."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).parent/'results';ROOT=OUT.parent.parent
full=(OUT/'acceptance.json').exists() and json.loads((OUT/'acceptance.json').read_text())['numerical_pass'];qpath=OUT/('gate_1' if full else 'gate_1_prefix_128');rpath=ROOT/'milestone33/results/gate_1'
a=json.loads((OUT/'audit.json').read_text());bits=[v['bits'] for v in a];d=np.load(qpath/'fields.npz');r=np.load(rpath/'fields.npz');ix=np.searchsorted(r['steps'],d['steps']);fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for name in ('D3Q19','D3Q7'):
    ax[0].semilogy(bits,[v['maxabs'][name] for v in a],'-o',label=name);ax[2].plot(bits,[v['resources'][name]['gates'] for v in a],'-o',label=name)
for key in ('alpha','velocity','pressure'):
    err=d[key]-r[key][ix];rmse=np.sqrt(np.mean(err**2,axis=tuple(range(1,err.ndim))));ax[1].semilogy(d['steps'],np.maximum(rmse,1e-19),'-o',label=key)
ax[0].set(title='Local equilibrium precision',xlabel='Fractional bits',ylabel='Maximum error [lu]');ax[1].set(title='Matched M33 trajectory',xlabel='Timestep',ylabel='Field RMSE [lu]');ax[2].set(title='Reference arithmetic cost',xlabel='Fractional bits',ylabel='Logical X/CX/CCX gates')
for a in ax:a.grid(alpha=.2);a.legend(fontsize=9)
fig.suptitle('M34 equilibrium arithmetic · '+('full accepted numerical replay' if full else '128-step prefix only; full acceptance pending'));fig.savefig(OUT/'benchmark.png',dpi=150);plt.close(fig)
