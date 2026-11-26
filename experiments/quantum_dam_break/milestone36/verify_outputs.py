"""Check actual saved arrays, VTK data values and animation frame counts."""
from pathlib import Path
import argparse,json,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
OUT=Path(__file__).parent/'results'

def verify(prefix):
    path=OUT/('gate_1_prefix_128' if prefix else 'gate_1');tag='prefix_' if prefix else '';d=np.load(path/'fields.npz');q=np.load(path/'interface_fields.npz');r=json.loads((path/'report.json').read_text());steps=d['steps'];n=3 if prefix else 21;assert len(steps)==n and np.array_equal(steps,q['steps']);assert np.array_equal(steps,np.arange(n)*64);shape=tuple(r['configuration']['shape']);cells=int(np.prod(shape));count=0
    mappings={'liquid_fraction':'alpha','phase_order_parameter':'phi','material_density_lu':'rho','dynamic_viscosity_lu':'mu','gauge_pressure_lu':'pressure','velocity_lu':'velocity','speed_lu':'speed','vertical_momentum_density_lu':'jz','dynamic_pressure_lu':'dynamic_pressure'}
    for pvd,mapping in [('dam_break.pvd',mappings),('interface.pvd',{'alpha':'alpha','chemical':'chemical','sharpening':'sharpening'})]:
        entries=ET.parse(path/pvd).findall('.//DataSet');assert len(entries)==n
        for i,entry in enumerate(entries):
            assert abs(float(entry.attrib['timestep'])-steps[i]*np.sqrt(r['configuration']['gravity']/r['configuration']['H']))<1e-15
            p=path/entry.attrib['file'];assert p.name==f'step_{steps[i]:04d}.vti';arrays=ET.parse(p).findall('.//CellData/DataArray');assert len(arrays)==len(mapping)
            for a in arrays:
                key=mapping[a.attrib['Name']];expected=(q[key] if key in ('chemical','sharpening') else d[key])[i];comp=int(a.attrib['NumberOfComponents']);v=np.fromstring(a.text,sep=' ');assert len(v)==cells*comp
                if comp==3:expected=np.moveaxis(expected,0,-1)
                assert np.isfinite(v).all() and np.array_equal(v,expected.ravel());count+=1
    keys=['phase_matched','chemical_multiangle','sharpening_multiangle'] if prefix else ['phase_matched','chemical_multiangle','sharpening_multiangle']+[x+'_multiangle' for x in ('uy','phi','speed','jz','pressure','rho','dynamic_pressure','mu')]
    for k in keys:
        with Image.open(OUT/f'{tag}{k}.gif') as im:assert im.n_frames==n and im.width>0 and im.height>0
    report=dict(prefix=prefix,frames=n,animation_count=len(keys),total_animation_frames=n*len(keys),vtk_files=2*n,verified_vtk_arrays=count,exact_data_roundtrip=True)
    (OUT/f'{tag}output_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',action='store_true');verify(p.parse_args().prefix)
