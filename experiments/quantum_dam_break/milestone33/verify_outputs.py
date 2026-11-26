"""Verify actual frame counts and VTK array sizes (not physical validation)."""
from pathlib import Path
import json,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
OUT=Path(__file__).parent/'results'
def main():
    data=np.load(OUT/'gate_1/fields.npz');steps=data['steps'];ncell=int(np.prod(data['alpha'].shape[1:]));assert len(steps)==21
    pvd=ET.parse(OUT/'gate_1/dam_break.pvd');sets=pvd.findall('.//DataSet');assert len(sets)==len(steps);counts=[]
    for i,ds in enumerate(sets):
        f=OUT/'gate_1'/ds.get('file');assert f.name==f'step_{int(steps[i]):04d}.vti';a=ET.parse(f).findall('.//CellData/DataArray');assert len(a)==9
        for x in a:assert np.fromstring(x.text,sep=' ').size==ncell*int(x.get('NumberOfComponents','1'))
        counts.append(len(a))
    frames={}
    for k in ('phi','speed','jz','pressure','uy','rho','mu','dynamic_pressure','phase_matched'):
        name='phase_matched.gif' if k=='phase_matched' else k+'_multiangle.gif'
        with Image.open(OUT/name) as im:frames[name]=im.n_frames;assert im.n_frames==len(steps)
    report=dict(snapshots=len(steps),cells=ncell,vtk_arrays_per_snapshot=counts,animation_frames=frames,total_animation_frames=sum(frames.values()),scope='Structural validation of actual numerical field exports')
    (OUT/'output_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
