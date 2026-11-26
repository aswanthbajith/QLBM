"""Full-grid one-step comparisons at initial and final states of accepted M34."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone35.run import config
from milestone35.solver import StencilDamBreak
from milestone34.solver import EquilibriumDamBreak
from milestone27.solver import ThreeDDamBreak
from milestone21.solver import hydrostatic
OUT=Path(__file__).parent/'results';ROOT=OUT.parent.parent
c,_=config();shape=c['shape'];kw={k:c[k] for k in ('shape','gravity','nu_liquid','sigma','xi','tau_phase')};r=ThreeDDamBreak(**kw);s=StencilDamBreak(**kw);o=EquilibriumDamBreak(**kw)
z,y,x=np.indices(shape,dtype=float);x+=.5;y+=.5;z+=.5
a0=.5*(1-np.tanh(np.maximum.reduce([x-shape[2]*.33,z-shape[0]*.65,abs(y-shape[1]/2)-c['reservoir_width']/2])/1.5));f,h=r.initialize(a0,hydrostatic(a0,r.mat(a0)[0],c['gravity']));bg=np.broadcast_to(a0.mean((1,2),keepdims=True),shape);s.set_hydrostatic_background(bg);o.set_hydrostatic_background(bg)
final=np.load(ROOT/'milestone34/results/gate_1/final_populations.npz');results=[]
for t,f,h in [(0,f,h),(1280,final['f'],final['h'])]:
    fs,hs=s.step(f,h);fo,ho=o.step(f,h);a=hs.sum(0);b=ho.sum(0)
    results.append(dict(input_step=t,cells=int(np.prod(shape)),hydro_population_maxabs=float(abs(fs-fo).max()),phase_population_maxabs=float(abs(hs-ho).max()),phase_rmse=float(np.sqrt(np.mean((a-b)**2))),relative_phase_mass_error=float(abs(hs.sum()-h.sum())/h.sum()),wet_disagreements=int(np.count_nonzero((a>=.5)!=(b>=.5)))))
assert all(max(v['hydro_population_maxabs'],v['phase_population_maxabs'])<1e-10 and v['wet_disagreements']==0 for v in results)
(OUT/'state_audit.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))
