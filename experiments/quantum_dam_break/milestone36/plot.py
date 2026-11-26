from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).parent/'results';r=json.loads((O/'audit.json').read_text());b=[x['bits'] for x in r]
f,a=plt.subplots(1,3,figsize=(12,4),layout='constrained');a[0].semilogy(b,[x['chemical_maxabs'] for x in r],'o-',label='Chemical potential');a[0].semilogy(b,[x['sharpening_maxabs'] for x in r],'s-',label='Sharpening coefficient');a[0].set(title='Maximum field error',xlabel='Fractional bits',ylabel='Absolute error');a[0].legend(fontsize=8)
a[1].semilogy(b,[x['capillary_acceleration_maxabs'] for x in r],'o-',label='Capillary acceleration');a[1].semilogy(b,[x['phase_source_maxabs'] for x in r],'s-',label='Phase sharpening source');a[1].set(title='Downstream force sensitivity',xlabel='Fractional bits',ylabel='Absolute error');a[1].legend(fontsize=8)
a[2].plot(b,[x['resources']['gates'] for x in r],'o-');a[2].set(title='Local logical gates',xlabel='Fractional bits',ylabel='X + CNOT + Toffoli');
for ax in a:ax.grid(alpha=.25);ax.set_xticks(b)
f.suptitle('M36 — Reversible interface polynomial | 21 saved M35 states per precision | 48 bits selected',fontweight='bold');f.savefig(O/'benchmark.png',dpi=140);plt.close(f)
