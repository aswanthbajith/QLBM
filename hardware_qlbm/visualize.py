"""Render exact stored simulation frames; no interpolation or artificial motion."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter
root=Path(__file__).resolve().parent/'results'
data=np.load(root/'dam_break_proxy_fields.npz'); fields=data['fields']; t=data['time']
fig,axs=plt.subplots(1,2,figsize=(8,4),layout='constrained');
a=axs[0].imshow(fields[0,0],origin='lower',vmin=0,vmax=1,cmap='Blues',interpolation='nearest');fig.colorbar(a,ax=axs[0],label='Liquid mass fraction');axs[0].set_title('Phase distribution')
b=axs[1].imshow(fields[0,1],origin='lower',vmin=fields[:,1].min(),vmax=fields[:,1].max(),cmap='viridis',interpolation='nearest');fig.colorbar(b,ax=axs[1],label='Density (lattice units)');axs[1].set_title('Density and velocity');x,y=np.meshgrid(np.arange(4),np.arange(4));q=axs[1].quiver(x,y,fields[0,3],fields[0,4],color='white',scale=.28,scale_units='xy',angles='xy');
for ax in axs:ax.set_xticks(range(4));ax.set_yticks(range(4));ax.set_xlabel('x');ax.set_ylabel('y')
def update(i):
 a.set_data(fields[i,0]);b.set_data(fields[i,1]);q.set_UVC(fields[i,3],fields[i,4]);fig.suptitle(f'4×4 hybrid dam-release proxy | step {t[i]}\nLocal gate simulation; not QPU data');return a,b,q
update(0);fig.savefig(root/'initial.png',dpi=150);update(len(t)-1);fig.savefig(root/'final.png',dpi=150);FuncAnimation(fig,update,frames=len(t),interval=500).save(root/'dam_release.gif',writer=PillowWriter(fps=2));plt.close(fig)
