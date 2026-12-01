"""Export recorded bounce-back snapshots only; no interpolated frames."""
from pathlib import Path
import argparse
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO
ROOT=Path(__file__).resolve().parent/'increment_results'
def run(source=None, output=None):
    source=Path(source) if source else ROOT/'dam_bounceback_fields.npz'
    output=Path(output) if output else ROOT
    output.mkdir(parents=True,exist_ok=True)
    z=np.load(source);fields=z['fields'];names=z['names'];times=z['time'];out=output/'vti';out.mkdir(exist_ok=True);gif=output/'gif';gif.mkdir(exist_ok=True)
    collection=ET.Element('VTKFile',type='Collection',version='0.1',byte_order='LittleEndian');coll=ET.SubElement(collection,'Collection')
    for t,frame in zip(times,fields):
        root=ET.Element('VTKFile',type='ImageData',version='1.0',byte_order='LittleEndian');im=ET.SubElement(root,'ImageData',WholeExtent='0 3 0 3 0 0',Origin='0 0 0',Spacing='1 1 1');piece=ET.SubElement(im,'Piece',Extent='0 3 0 3 0 0');point=ET.SubElement(piece,'PointData',Scalars='liquid_mass_fraction',Vectors='velocity');ET.SubElement(piece,'CellData')
        for name,a in zip(names,frame):ET.SubElement(point,'DataArray',type='Float64',Name=str(name),format='ascii').text=' '.join(map(str,a.ravel()))
        vec=np.stack((frame[6],frame[7],np.zeros_like(frame[6])),axis=-1);ET.SubElement(point,'DataArray',type='Float64',Name='velocity',NumberOfComponents='3',format='ascii').text=' '.join(map(str,vec.ravel()))
        file=f'frame_{int(t):03d}.vti';ET.ElementTree(root).write(out/file,encoding='utf-8',xml_declaration=True);ET.SubElement(coll,'DataSet',timestep=str(t),group='',part='0',file=file)
    ET.ElementTree(collection).write(out/'series.pvd',encoding='utf-8',xml_declaration=True)
    for i,name in enumerate(names):
        images=[];low=float(fields[:,i].min());high=float(fields[:,i].max());high=max(high,low+1e-12)
        for t,frame in zip(times,fields):
            fig,ax=plt.subplots(figsize=(5,4),dpi=110);img=ax.imshow(frame[i],origin='lower',interpolation='nearest',vmin=low,vmax=high);fig.colorbar(img,ax=ax,shrink=.8);ax.set(title=f'{str(name).replace("_"," ")} | step {t}',xlabel='x (lattice units)',ylabel='y (lattice units)',xticks=range(4),yticks=range(4));fig.text(.5,.015,'Hybrid gate simulation • reduced dam-release proxy • NOT physical QPU',ha='center',fontsize=8);fig.tight_layout(rect=(0,.04,1,1));buf=BytesIO();fig.savefig(buf,format='png');plt.close(fig);buf.seek(0);images.append(Image.open(buf).convert('RGB'))
        images[0].save(gif/f'{name}.gif',save_all=True,append_images=images[1:],duration=450,loop=0,disposal=2)
    images=[];scale=max(np.max(fields[:,8]),1e-10)
    for t,frame in zip(times,fields):
        fig,ax=plt.subplots(figsize=(5,4),dpi=110);img=ax.imshow(frame[2],origin='lower',vmin=0,vmax=1,interpolation='nearest');ax.quiver(*np.meshgrid(range(4),range(4)),frame[6],frame[7],angles='xy',scale_units='xy',scale=scale*1.5,color='black');fig.colorbar(img,ax=ax,shrink=.8,label='liquid mass fraction');ax.set(title=f'Liquid fraction and velocity | step {t}',xlabel='x',ylabel='y',xticks=range(4),yticks=range(4));fig.text(.5,.015,'Hybrid gate simulation • reduced dam-release proxy • NOT physical QPU',ha='center',fontsize=8);fig.tight_layout(rect=(0,.04,1,1));buf=BytesIO();fig.savefig(buf,format='png');plt.close(fig);buf.seek(0);images.append(Image.open(buf).convert('RGB'))
    images[0].save(gif/'velocity_vectors.gif',save_all=True,append_images=images[1:],duration=450,loop=0,disposal=2)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,help='NPZ snapshots; defaults to the recovered legacy result')
    ap.add_argument('--output',type=Path,help='new output directory; defaults to increment_results')
    args=ap.parse_args();run(args.input,args.output)
