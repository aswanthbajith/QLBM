"""Export and visualize gate-computed chemical potential and sharpening coefficient.
These are sampled from saved physical fields using the same circuit as evolution.
Full M35 baseline sets the colour limits for prefix and full trajectory.
"""
from pathlib import Path
import sys,argparse,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from matplotlib.colors import Normalize,TwoSlopeNorm
from milestone35.arithmetic import Stencil
from milestone36.arithmetic import InterfacePolynomial
from milestone27.render import SPECS,frame,limits,toimage
from milestone29.render import load
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone35/results/gate_1'
SPECS.update({'chemical':('Chemical potential',r'$\mu_\phi$ [lu]','RdBu_r','signed'),'sharpening':('Allen–Cahn sharpening coefficient',r'$4\alpha(1-\alpha)/\xi$ [lu$^{-1}$]','viridis','positive')})

def write_vtk(path,fields,steps,c):
    folder=path/'interface_vtk';folder.mkdir(exist_ok=True);nz,ny,nx=c['shape'];extent=f'0 {nx} 0 {ny} 0 {nz}';entries=[]
    for i,t in enumerate(steps):
        arrays=[]
        for key in ('alpha','chemical','sharpening'):
            vals=fields[key][i];arrays.append(f'<DataArray type="Float64" Name="{key}" NumberOfComponents="1" format="ascii">'+' '.join(format(v,'.17g') for v in vals.ravel())+'</DataArray>')
        file=f'step_{t:04d}.vti';(folder/file).write_text(f'<?xml version="1.0"?><VTKFile type="ImageData" version="1.0" byte_order="LittleEndian"><ImageData WholeExtent="{extent}" Origin="0 0 0" Spacing="1 1 1"><Piece Extent="{extent}"><CellData Scalars="chemical">'+''.join(arrays)+'</CellData></Piece></ImageData></VTKFile>\n');entries.append(f'<DataSet timestep="{t*np.sqrt(c["gravity"]/c["H"]):.17g}" group="" part="0" file="interface_vtk/{file}"/>')
    (path/'interface.pvd').write_text('<?xml version="1.0"?><VTKFile type="Collection" version="1.0" byte_order="LittleEndian"><Collection>'+''.join(entries)+'</Collection></VTKFile>\n')

def main(prefix):
    path=OUT/('gate_1_prefix_128' if prefix else 'gate_1');tag='prefix_' if prefix else '';d=load(path/'fields.npz');r=load(BASE/'fields.npz');report=json.loads((path/'report.json').read_text());c=report['configuration'];s=Stencil(48);q=InterfacePolynomial(48,c['xi']);xi=c['xi'];sigma=c['sigma']
    for dataset,gate in ((d,True),(r,False)):
        mu=[];sh=[]
        for a in dataset['alpha']:
            _,l=s.compute(a)
            if gate:m,k=q.compute(a,l,sigma)
            else:m=48*sigma/xi*a*(a-1)*(a-.5)-1.5*sigma*xi*l;k=4*a*(1-a)/xi
            mu.append(m);sh.append(k)
        dataset.update(chemical=np.stack(mu),sharpening=np.stack(sh))
    np.savez_compressed(path/'interface_fields.npz',steps=d['steps'],chemical=d['chemical'],sharpening=d['sharpening']);write_vtk(path,d,d['steps'],c)
    for key in ('chemical','sharpening'):
        lo,hi=limits(key,np.concatenate((r[key],d[key])));norm=TwoSlopeNorm(0,vmin=lo,vmax=hi) if lo<0<hi else Normalize(lo,hi);ims=[]
        for i,t in enumerate(d['steps']):
            f=frame(d,key,i,norm,report);f.suptitle(f'M36 | {SPECS[key][0]} | step {int(t):04d}\n'+('Initial 128/1280 steps only · ' if prefix else '')+'Reversible gate arithmetic · matched M35 scale · hybrid simulation',fontsize=12,fontweight='bold');im=toimage(f);ims.append(im)
            if i in (0,len(d['steps'])//2,len(d['steps'])-1):im.save(OUT/f'{tag}{key}_step_{int(t):04d}.png')
        ims[0].save(OUT/f'{tag}{key}_multiangle.gif',save_all=True,append_images=ims[1:],duration=350 if prefix else 180,loop=0,optimize=True);print(key,len(ims),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',action='store_true');main(p.parse_args().prefix)
