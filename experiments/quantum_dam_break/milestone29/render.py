"""Matched-time, matched-colour-scale views. Never interpolate temporal data."""
from pathlib import Path
import sys,json,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from milestone27.render import SPECS,limits,center_slice,contour,tank,mesh,toimage
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone27/results/gate'

def load(p):
    with np.load(p) as d:return {k:d[k] for k in d.files}

def phase_frame(r,q,i):
    fig=plt.figure(figsize=(13,7.4),dpi=100,layout='constrained');gs=fig.add_gridspec(2,4,width_ratios=[1.25,1,1,1.2]);cm='coolwarm';norm=Normalize(-1,1);axes=[]
    for row,(d,label) in enumerate([(r,'M27 baseline'),(q,'M29 quantum arithmetic')]):
        a=d['alpha'][i];v=d['phi'][i];nz,ny,nx=a.shape;x=np.arange(nx)+.5;y=np.arange(ny)+.5;z=np.arange(nz)+.5
        views=[(center_slice(v,1),center_slice(a,1),x,z,(0,nx,0,nz),'Side elevation X–Z','Z'),(center_slice(v,0),center_slice(a,0),x,y,(0,nx,0,ny),'Mid-height plan X–Y','Y'),(v[0],a[0],x,y,(0,nx,0,ny),'Near-floor plan X–Y','Y')]
        for col,(s,b,xx,yy,ext,title,yl) in enumerate(views):
            ax=fig.add_subplot(gs[row,col]);ax.imshow(s,origin='lower',extent=ext,cmap=cm,norm=norm,interpolation='nearest');contour(ax,xx,yy,b);ax.set(title=title if row==0 else '',xlabel='X [lu]',ylabel=(label+'\n'+yl+' [lu]' if col==0 else yl+' [lu]'));ax.set_aspect('equal');axes.append(ax)
        ax=fig.add_subplot(gs[row,3],projection='3d');m=mesh(a)
        if m is not None:
            vtx,faces=m;ax.add_collection3d(Poly3DCollection(vtx[faces][:,:,::-1],facecolors='#1676a1',edgecolors='none',alpha=.98))
        tank(ax,nx,ny,nz);ax.set_title('3D liquid interface' if row==0 else '');axes.append(ax)
    err=float(np.sqrt(np.mean((r['alpha'][i]-q['alpha'][i])**2)));step=int(r['steps'][i]);fig.suptitle(f'Complete dam-break replay | timestep {step:04d}\nMatched grid, time and scales | liquid-fraction RMSE = {err:.3e}',fontweight='bold',fontsize=15);fig.colorbar(ScalarMappable(norm=norm,cmap=cm),ax=axes,location='bottom',shrink=.60,pad=.01,aspect=45,label='Phase order parameter φ (−1 = air, +1 = liquid)');return fig

def fields_frame(r,q,i,keys):
    fig,ax=plt.subplots(2,len(keys),figsize=(3.8*len(keys),5.4),dpi=100,layout='constrained');ax=np.asarray(ax).reshape(2,len(keys));step=int(r['steps'][i]);nz,ny,nx=r['alpha'][i].shape
    for col,k in enumerate(keys):
        title,lab,cmap,_=SPECS[k];rr=r['velocity'][:,1] if k=='uy' else r[k];qq=q['velocity'][:,1] if k=='uy' else q[k];lo,hi=limits(k,np.concatenate([rr,qq],axis=0));norm=TwoSlopeNorm(0,vmin=lo,vmax=hi) if lo<0<hi else Normalize(lo,hi)
        for row,(v,d,label) in enumerate([(rr,r,'M27 baseline'),(qq,q,'M29 quantum')]):
            a=ax[row,col];a.imshow(center_slice(v[i],1),origin='lower',extent=(0,nx,0,nz),cmap=cmap,norm=norm,interpolation='nearest');contour(a,np.arange(nx)+.5,np.arange(nz)+.5,center_slice(d['alpha'][i],1));a.set(title=title if row==0 else '',xlabel='X [lu]',ylabel=(label+'\nZ [lu]' if col==0 else 'Z [lu]'))
        fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=list(ax[:,col]),location='bottom',shrink=.8,pad=.04,label=lab)
    fig.suptitle(f'Matched physical fields · centre-span X–Z plane · step {step:04d}\nOne common scale per field across both complete simulations',fontweight='bold');return fig

def main():
    r=load(BASE/'fields.npz');q=load(OUT/'fields.npz');assert np.array_equal(r['steps'],q['steps'])
    for name,func in [('phase_matched',lambda i:phase_frame(r,q,i)),('flow_matched',lambda i:fields_frame(r,q,i,['speed','jz','pressure','uy'])),('material_matched',lambda i:fields_frame(r,q,i,['rho','mu','dynamic_pressure']))]:
        ims=[]
        for i in range(len(q['steps'])):
            im=toimage(func(i));ims.append(im)
            if i in (0,len(q['steps'])//2,len(q['steps'])-1):im.save(OUT/f'{name}_{int(q["steps"][i]):04d}.png')
        ims[0].save(OUT/(name+'.gif'),save_all=True,append_images=ims[1:],duration=220,loop=0,optimize=True);print(name,len(ims),flush=True)
    comp=list(csv.DictReader((OUT/'comparison.csv').open()));hist=list(csv.DictReader((OUT/'history.csv').open()));old=list(csv.DictReader((BASE/'history.csv').open()));t=np.array([int(x['step']) for x in hist]);ts=np.array([int(x['step']) for x in comp]);fig,ax=plt.subplots(2,2,figsize=(12,7),layout='constrained');
    for k,label in [('front','Front'),('left_height','Remaining height'),('floor_width','Wetted width')]:
        ax[0,0].plot(t,[float(x[k]) for x in old],label=f'{label} M27');ax[0,0].plot(t,[float(x[k]) for x in hist],ls='--',label=f'{label} M29')
    ax[0,0].set(title='Macroscopic dam-break motion',xlabel='Step',ylabel='Cells');ax[0,0].legend(fontsize=7,ncol=2)
    for k in ['alpha','velocity','rho','mu','pressure']:ax[0,1].semilogy(ts,np.maximum([float(x[k+'_rmse']) for x in comp],1e-18),label=k)
    ax[0,1].set(title='Matched full-volume field errors',xlabel='Step',ylabel='RMSE [lu]');ax[0,1].legend(fontsize=8)
    ax[1,0].plot(t,[float(x['com_z']) for x in old],label='M27');ax[1,0].plot(t,[float(x['com_z']) for x in hist],ls='--',label='M29');ax[1,0].set(title='Liquid centre of mass',xlabel='Step',ylabel='Height [lu]');ax[1,0].legend()
    for k,label in [('raw_phase_relative_error','Raw populations'),('decoded_phase_relative_error','Quantum-decoded phase')]:ax[1,1].semilogy(t,np.maximum([float(x[k]) for x in hist],1e-18),label=label)
    ax[1,1].set(title='Phase mass drift',xlabel='Step',ylabel='Relative error');ax[1,1].legend()
    for a in ax.ravel():a.grid(alpha=.2)
    fig.suptitle('M29 · Full trajectory regression of already-converted quantum operators',fontweight='bold');fig.savefig(OUT/'benchmark.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
