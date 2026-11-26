from pathlib import Path
import sys,json,csv,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm
from milestone26.render import frame,toimage,limits,SPECS,center_slice
OUT=Path(__file__).parent/'results'

def load_history(p):
    return np.genfromtxt(p,delimiter=',',names=True)

def render_fields(folder,fields=('phi','speed','jz','pressure')):
    r=json.loads((folder/'report.json').read_text());d=np.load(folder/'fields.npz');c=r['configuration'];label='M30 · nominal Re 98,847 · '+('hybrid quantum-subroutine' if r['mode']=='gate' else 'classical reference')+' · not experimentally validated'
    for k in fields:
        lo,hi=limits(k,d[k]);norm=TwoSlopeNorm(0,vmin=lo,vmax=hi) if lo<0<hi else Normalize(lo,hi);frames=[]
        for i in range(len(d['steps'])):
            f=frame(d,k,i,norm,r);t=int(d['steps'][i]);f.suptitle(f'{SPECS[k][0]} | step {t:04d} | t = {t*r["SI"]["dt_s"]:.4f} s\n{label}',fontsize=12,fontweight='bold');im=toimage(f);frames.append(im)
            if i in (0,len(d['steps'])//2,len(d['steps'])-1):im.save(folder/f'{k}_step_{t:04d}.png')
        frames[0].save(folder/f'{k}_multiangle.gif',save_all=True,append_images=frames[1:],duration=180,loop=0,optimize=True)
        print('render',k,flush=True)

def plot_comparison():
    old=np.load(OUT.parent.parent/'milestone29/results/fields.npz');new=np.load(OUT/'reference_1/fields.npz');coarse=np.load(OUT/'reference_0.5/fields.npz');rs=[old,new,coarse];names=['M29 · Re 212','M30 · Re 98,847','M30 · coarse grid'];fig,axs=plt.subplots(3,5,figsize=(15,6),layout='constrained');idx=[0,5,10,15,20]
    for j,d in enumerate(rs):
        for i,k in enumerate(idx):
            a=d['alpha'][k];nz,ny,nx=a.shape;ax=axs[j,i];v=center_slice(a,1);ax.imshow(v,origin='lower',cmap='Blues',vmin=0,vmax=1,extent=(0,32,0,16),interpolation='nearest');ax.contour((np.arange(nx)+.5)*32/nx,(np.arange(nz)+.5)*16/nz,v,levels=[.5],colors='black',linewidths=.6);ax.set(xticks=[],yticks=[]);ax.set_aspect('equal');
            if i==0:ax.set_ylabel(names[j],fontsize=10)
            if j==0:ax.set_title(f't = {k/20*.31680994418659464:.3f} s')
    fig.suptitle('Matched physical times • side elevation • liquid fraction (0 air, 1 liquid)\nM30 parameter-calibrated reference vs historical M29 and coarse grid',fontsize=14);fig.savefig(OUT/'dam_comparison.png',dpi=160);plt.close(fig)

def plot_benchmarks():
    b=json.loads((OUT/'physical_benchmarks.json').read_text());prof=np.load(OUT/'channel_profiles.npz');fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained');ax=axs[0,0]
    for var in ('legacy','face_harmonic','face_arithmetic'):
        v=prof[f'32_0_{var}'];z=(np.arange(32)+.5)/32;ax.plot(v[0]/v[1].max(),z,label=var)
    ax.plot(v[1]/v[1].max(),z,'k--',label='analytical');ax.axhline(.5,color='gray',ls=':');ax.set(xlabel='Velocity / analytical peak',ylabel='z/H',title='Sharp interface · layered Poiseuille');ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax=axs[0,1]
    for mat in ('water','air'):
        q=[q for q in b['shear'] if q['material']==mat];ax.loglog([q['wavelength'] for q in q],[100*q['relative_error'] for q in q],'-o',label=mat)
    ax.set(xlabel='Shear wavelength [cells]',ylabel='Viscosity error [%]',title='Homogeneous shear eigenmode');ax.grid(alpha=.2);ax.legend()
    ax=axs[1,0]
    for d in b['droplets']:
        q=load_history(OUT/f'drop_{d["grid"]}_{d["R"]}.csv');ax.plot(q['step'],q['pressure_jump']/q['laplace_target'],label=f'R={d["R"]}, N={d["grid"]}')
    ax.axhline(1,color='black',ls='--',label='Laplace target');ax.set(xlabel='Step',ylabel='Measured / Laplace pressure jump',title='Dynamic spherical droplet • no imposed pressure jump');ax.legend();ax.grid(alpha=.2)
    ax=axs[1,1]
    for p,label,h in [(OUT.parent.parent/'milestone29/results/history.csv','M29',10.4),(OUT/'reference_1/history.csv','M30 fine',10.4),(OUT/'reference_0.5/history.csv','M30 coarse',5.2)]:
        q=load_history(p);ax.plot(q['t_star'],q['front']/h,label=label)
    ax.set(xlabel='Dimensionless time',ylabel='Front/H',title='Dam-release grid and calibration sensitivity');ax.legend();ax.grid(alpha=.2)
    fig.savefig(OUT/'physical_validation.png',dpi=160);plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['gate','reference'],default='gate');p.add_argument('--benchmarks-only',action='store_true');a=p.parse_args();plot_comparison()
    if (OUT/'physical_benchmarks.json').exists():plot_benchmarks()
    if not a.benchmarks_only:render_fields(OUT/f'{a.mode}_1')
