"""Gate-level matrix, inverse, complex norm and actual population tests."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone19.collision import M19,M7
from milestone33.solver import HYDRO,PHASE
OUT=Path(__file__).parent/'results';ROOT=OUT.parent.parent

def main():
    rng=np.random.default_rng(33);result={}
    for name,U,M,key in [('D3Q19',HYDRO,M19,'f'),('D3Q7',PHASE,M7,'h')]:
        I=np.eye(U.dim);A=I.copy();A[:U.q,:U.q]=M
        x=rng.normal(size=(U.dim,32))+1j*rng.normal(size=(U.dim,32));x/=np.linalg.norm(x);y=U.apply(x)
        f=np.load(ROOT/'milestone32/results/gate_1/final_populations.npz')[key];z=U.transform(f);ref=(M@f.reshape(U.q,-1)).reshape(f.shape)
        result[name]=dict(resources=U.resources(),basis_maxabs=float(abs(U.apply(I)-A).max()),inverse_maxabs=float(abs(U.apply(y,True)-x).max()),complex_matrix_maxabs=float(abs(y-A@x).max()),norm_error=float(abs(np.linalg.norm(y)-1)),padding_maxabs=float(abs(U.apply(I)[:U.q,U.q:]).max()),actual_population_forward_maxabs=float(abs(z-ref).max()),actual_population_roundtrip_maxabs=float(abs(U.transform(z,True)-f).max()))
    assert all(max(v for k,v in x.items() if k!='resources')<1e-12 for x in result.values())
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
