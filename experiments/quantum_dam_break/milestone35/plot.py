from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).parent/'results';a=json.loads((O/'audit.json').read_text());x=[v['bits'] for v in a];fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained');
for key,label in [('phase_gradient_maxabs','Phase gradient'),('phase_laplacian_maxabs','Phase Laplacian'),('velocity_gradient_maxabs','Velocity gradient')]:ax[0].semilogy(x,[v[key] for v in a],marker='o',label=label)
ax[0].set(xlabel='Fractional bits',ylabel='Maximum absolute error [lu]',title='Gate arithmetic vs M34 stencil');ax[0].legend();ax[0].grid(alpha=.25)
ax[1].plot(x,[v['joint_resources']['gates'] for v in a],marker='o',label='Gradient + Laplacian');ax[1].plot(x,[v['gradient_resources']['gates'] for v in a],marker='o',label='Gradient only');ax[1].set(xlabel='Fractional bits',ylabel='Logical X / CX / CCX count',title='Local circuit cost');ax[1].legend();ax[1].grid(alpha=.25);fig.suptitle('M35 precision and resource audit · 48-bit evaluated at all 21 M34 snapshots');fig.savefig(O/'benchmark.png',dpi=150);plt.close(fig)
