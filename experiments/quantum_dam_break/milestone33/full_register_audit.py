"""Complex full 8192-position direction-register gate verification."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from milestone33.solver import HYDRO,PHASE
from milestone19.collision import M19,M7
import numpy as np
rng=np.random.default_rng(2026);out={}
for n,U,M in [('D3Q19',HYDRO,M19),('D3Q7',PHASE,M7)]:
    x=np.zeros((U.dim,8192),complex);x[:U.q]=rng.normal(size=(U.q,8192))+1j*rng.normal(size=(U.q,8192));x/=np.linalg.norm(x);y=U.apply(x);ref=M@x[:U.q];back=U.apply(y,True)
    out[n]={'position_qubits':13,'total_register_qubits':13+U.qubits,'norm_error':float(abs(np.linalg.norm(y)-1)),'max_complex_amplitude_error':float(abs(y[:U.q]-ref).max()),'inverse_error':float(abs(back-x).max()),'padding_leakage':float(abs(y[U.q:]).max())};assert max(out[n][k] for k in ('norm_error','max_complex_amplitude_error','inverse_error','padding_leakage'))<1e-12
(Path(__file__).parent/'results/full_register_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
