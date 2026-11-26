"""Check actual frames and VTK data sizes; no assertion of physical validity."""
from pathlib import Path
import argparse,json,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
OUT=Path(__file__).parent/'results'
def main(prefix=False):
    path=OUT/('gate_1_prefix_128' if prefix else 'gate_1');tag='prefix_' if prefix else '';d=np.load(path/'fields.npz');steps=d['steps'];ncell=int(np.prod(d['alpha'].shape[1:]));assert len(steps)==(3 if prefix else 21)
    sets=ET.parse(path/'dam_break.pvd').findall('.//DataSet');assert len(sets)==len(steps);counts=[]
    for i,ds in enumerate(sets):
        f=path/ds.get('file');assert f.name==f'step_{int(steps[i]):04d}.vti';a=ET.parse(f).findall('.//CellData/DataArray');assert len(a)==9
        for x in a:assert np.fromstring(x.text,sep=' ').size==ncell*int(x.get('NumberOfComponents','1'))
        counts.append(len(a))
    frames={}
    for k in ('phi','speed','jz','pressure','uy','rho','mu','dynamic_pressure','phase_matched'):
        name=tag+('phase_matched.gif' if k=='phase_matched' else k+'_multiangle.gif')
        with Image.open(OUT/name) as im:frames[name]=im.n_frames;assert im.n_frames==len(steps)
    report=dict(snapshots=len(steps),cells=ncell,vtk_arrays_per_snapshot=counts,animation_frames=frames,total_animation_frames=sum(frames.values()),scope='Structural validation of numerical field exports; prefix only' if prefix else 'Structural validation of full numerical field exports')
    (OUT/f'{tag}output_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',action='store_true');main(p.parse_args().prefix)
