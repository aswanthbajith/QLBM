"""Matched M30/M31 full-time figures and gate-recomputed material outputs.
Derived fields are recomputed from saved quantized material fields, not invented time frames.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm
from milestone27.render import SPECS,frame,limits,toimage
from milestone31.arithmetic import Derived
from milestone29 import render as matched
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone30/results/gate_1'

def main():
    r=matched.load(BASE/'fields.npz');q=matched.load(OUT/'gate_1/fields.npz');report=json.loads((OUT/'gate_1/report.json').read_text());assert np.array_equal(q['steps'],r['steps']);d=Derived(40);S=d.S
    shape=q['rho'].shape;derived=[]
    for rho,mu in zip(q['rho'],q['mu']):
        v=np.column_stack([np.zeros(rho.size,np.int64),np.rint(rho.ravel()*S).astype(np.int64),np.rint(mu.ravel()*S).astype(np.int64)])
        derived.append(d.evaluate(v,verify=False)[:,1:]/S)
    o=np.stack(derived);q['nu']=o[:,:,0].reshape(shape);q['rate']=o[:,:,1].reshape(shape);r['nu']=r['mu']/r['rho'];r['rate']=2*r['rho']/(r['rho']+6*r['mu']);np.savez_compressed(OUT/'derived_fields.npz',steps=q['steps'],nu=q['nu'],rate=q['rate'])
    # VTK: add two derived arrays to the actual M31 time series.
    import xml.etree.ElementTree as ET
    for i,t in enumerate(q['steps']):
        file=OUT/'gate_1/vtk'/f'step_{int(t):04d}.vti';tree=ET.parse(file);cd=tree.find('.//CellData')
        for key,name in [('nu','kinematic_viscosity_lu'),('rate','MRT_shear_relaxation_rate')]:
            for old in list(cd):
                if old.get('Name')==name:cd.remove(old)
            el=ET.SubElement(cd,'DataArray',type='Float64',Name=name,NumberOfComponents='1',format='ascii');el.text=' '.join(format(x,'.17g') for x in q[key][i].ravel())
        tree.write(file,encoding='utf-8',xml_declaration=True)
    SPECS.update(nu=('Kinematic viscosity',r'$\nu$ [lu]','cividis','positive'),rate=('MRT shear relaxation rate',r'$s_\nu$','viridis','positive'))
    for k in ('phi','speed','jz','pressure','nu','rate'):
        lo,hi=limits(k,np.concatenate([r[k],q[k]],axis=0));
        if k=='rate':lo=min(float(r[k].min()),float(q[k].min()))
        norm=TwoSlopeNorm(0,vmin=lo,vmax=hi) if lo<0<hi else Normalize(lo,hi);ims=[]
        for i,t in enumerate(q['steps']):
            f=frame(q,k,i,norm,report);f.suptitle(f'M31 | {SPECS[k][0]} | step {int(t):04d}\nMatched M30 scale · nominal Re 98,847 · simulated quantum subroutines · not experimentally validated',fontsize=12,fontweight='bold');im=toimage(f);ims.append(im)
            if i in (0,10,20):im.save(OUT/f'{k}_step_{int(t):04d}.png')
        ims[0].save(OUT/f'{k}_multiangle.gif',save_all=True,append_images=ims[1:],duration=180,loop=0,optimize=True);print('rendered',k,flush=True)
    # Matched side by side, use exact original rendering helper but update labels.
    ims=[]
    for i,t in enumerate(q['steps']):
        fig=matched.phase_frame(r,q,i)
        for ax in fig.axes:
            label=ax.get_ylabel().replace('M27 baseline','M30 baseline').replace('M29 quantum arithmetic','M31 quantum arithmetic');ax.set_ylabel(label)
        im=toimage(fig);ims.append(im)
        if i in (0,10,20):im.save(OUT/f'phase_matched_{int(t):04d}.png')
    ims[0].save(OUT/'phase_matched.gif',save_all=True,append_images=ims[1:],duration=180,loop=0,optimize=True)
    a=json.loads((OUT/'audit.json').read_text())['precision'];fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained');ks=[x['k'] for x in a]
    ax[0].semilogy(ks,[100*x['max_relative_nu_error'] for x in a],'-o');ax[0].axhline(.01,ls='--',color='k',label='0.01% target');ax[0].set(title='Precision selection',xlabel='Fractional bits',ylabel='Max relative viscosity error [%]');ax[0].legend()
    for key in ('alpha','velocity','pressure'):
        err=np.sqrt(np.mean((q[key]-r[key])**2,axis=tuple(range(1,q[key].ndim))));ax[1].semilogy(q['steps'],np.maximum(err,1e-18),label=key)
    ax[1].set(title='M31 vs M30 gate trajectory',xlabel='Timestep',ylabel='RMSE [lu]');ax[1].legend()
    ax[2].plot(ks,[x['resources']['gates'] for x in a],'-o');ax[2].set(title='Joint circuit cost',xlabel='Fractional bits',ylabel='Logical X/CX/CCX gates')
    for z in ax:z.grid(alpha=.2)
    fig.savefig(OUT/'benchmark.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
