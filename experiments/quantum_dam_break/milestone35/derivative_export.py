"""Companion ParaView time series for all derivative arrays (cell-centred)."""
from pathlib import Path
import argparse,json,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
OUT=Path(__file__).parent/'results'
def main(prefix=False):
    path=OUT/('gate_1_prefix_128' if prefix else 'gate_1');tag='prefix_' if prefix else '';d=np.load(path/'derivative_fields.npz');a=np.load(path/'fields.npz');q=json.loads((path/'report.json').read_text());nz,ny,nx=q['configuration']['shape'];ncell=nz*ny*nx;extent=f'0 {nx} 0 {ny} 0 {nz}';folder=path/'derivative_vtk';folder.mkdir(exist_ok=True);entries=[];assert np.array_equal(d['steps'],a['steps'])
    for i,t in enumerate(d['steps']):
        g=d['grad_alpha'][i];l=d['lap_alpha'][i];u=d['grad_u'][i];fields=[('liquid_fraction',a['alpha'][i],1),('phase_gradient',np.moveaxis(g,0,-1),3),('phase_gradient_magnitude',np.linalg.norm(g,axis=0),1),('phase_laplacian',l,1),('velocity_gradient_tensor',np.moveaxis(u,(0,1),(-2,-1)),9),('velocity_gradient_frobenius_norm',np.sqrt(np.sum(u*u,axis=(0,1))),1)]
        arrays=''.join(f'<DataArray type="Float64" Name="{name}" NumberOfComponents="{nc}" format="ascii">'+ ' '.join(format(v,'.17g') for v in val.ravel())+'</DataArray>' for name,val,nc in fields)
        filename=f'step_{int(t):04d}.vti';f=folder/filename;f.write_text(f'<?xml version="1.0"?><VTKFile type="ImageData" version="1.0" byte_order="LittleEndian"><ImageData WholeExtent="{extent}" Origin="0 0 0" Spacing="1 1 1"><Piece Extent="{extent}"><CellData Vectors="phase_gradient" Scalars="phase_laplacian">{arrays}</CellData></Piece></ImageData></VTKFile>\n')
        parsed=ET.parse(f).findall('.//CellData/DataArray');assert len(parsed)==6
        for p,(name,v,nc) in zip(parsed,fields):
            assert p.get('Name')==name and int(p.get('NumberOfComponents'))==nc;assert np.array_equal(np.fromstring(p.text,sep=' '),v.ravel());assert v.size==nc*ncell
        entries.append(f'<DataSet timestep="{int(t)*np.sqrt(q["configuration"]["gravity"]/q["configuration"]["H"]):.17g}" group="" part="0" file="derivative_vtk/{filename}"/>')
    (path/'derivatives.pvd').write_text('<?xml version="1.0"?><VTKFile type="Collection" version="1.0" byte_order="LittleEndian"><Collection>'+''.join(entries)+'</Collection></VTKFile>\n');frames={}
    for k in ('grad_alpha','lap_alpha','grad_u'):
        with Image.open(OUT/f'{tag}{k}_multiangle.gif') as im:frames[k]=im.n_frames;assert im.n_frames==len(d['steps'])
    report=dict(snapshots=len(d['steps']),cells=ncell,arrays_per_snapshot=6,values_exact_roundtrip=True,animation_frames=frames,scope='Diagnostics on saved states; velocity derivative uses final velocity, not predictor')
    (OUT/f'{tag}derivative_export_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',action='store_true');main(p.parse_args().prefix)
