"""Sensitivity to deliberately rounded controlled-RY angles (not a noise model)."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone33.solver import HYDRO,PHASE
from milestone33.unitary import execute
from milestone19.collision import M19,M7
OUT=Path(__file__).parent/'results';ROOT=OUT.parent.parent
report={}
for name,U,M,key in [('D3Q19',HYDRO,M19,'f'),('D3Q7',PHASE,M7,'h')]:
    f=np.load(ROOT/'milestone32/results/gate_1/final_populations.npz')[key].reshape(U.q,-1);x=np.zeros((U.dim,f.shape[1]));x[:U.q]=f;ref=M@f;rows=[]
    for b in (12,16,20,24,28,32):
        gates=U.gates.copy();ids=gates[:,0]==1;step=2*np.pi/(1<<b);theta=2*np.arctan2(gates[ids,4],gates[ids,3]);t=np.rint(theta/step)*step/2;gates[ids,3]=np.cos(t);gates[ids,4]=np.sin(t)
        A=execute(np.eye(U.dim),gates);err=A[:U.q,:U.q]-M;y=execute(x,gates)[:U.q];rows.append(dict(angle_grid_bits=b,operator_maxabs=float(abs(err).max()),operator_spectral_error=float(np.linalg.norm(err,2)),actual_population_maxabs=float(abs(y-ref).max()),orthogonality_error=float(abs(A.T@A-np.eye(U.dim)).max()),padding_leakage=float(abs(A[U.q:,:U.q]).max())))
    report[name]=rows
(OUT/'angle_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
