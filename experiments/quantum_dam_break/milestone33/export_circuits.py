"""Portable logical gate specification with explicit control states.
Independent bit-mask evaluator verifies the physical controlled-gate semantics.
"""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone33.solver import HYDRO,PHASE
from milestone19.collision import M19,M7
OUT=Path(__file__).parent/'results'

def manifest(U):
    ops=[]
    for typ,a,b,c,s in U.gates:
        a,b=int(a),int(b)
        if typ==2:ops.append(dict(gate='selective_phase',pattern=a,angle_rad=np.pi));continue
        target=(a^b).bit_length()-1;mask=(U.dim-1)^(1<<target)
        op=dict(gate='MCX' if typ==0 else 'MCRY',target=target,control_mask=mask,control_state=a&mask)
        if typ==1:op['angle_rad']=float(2*np.arctan2(s,c)*(-1 if a>>target&1 else 1))
        ops.append(op)
    return dict(direction_qubits=U.qubits,endianness='little',padding='identity',gates=ops)

def independent(spec):
    dim=1<<spec['direction_qubits'];state=np.eye(dim,dtype=complex)
    for op in spec['gates']:
        if op['gate']=='selective_phase':state[op['pattern']]*=np.exp(1j*op['angle_rad']);continue
        t=1<<op['target'];i=op['control_state'];j=i|t
        assert (i&op['control_mask'])==i and not i&t and op['control_mask']==(dim-1)^t
        if op['gate']=='MCX':state[[i,j]]=state[[j,i]]
        else:
            c=np.cos(op['angle_rad']/2);s=np.sin(op['angle_rad']/2);x,y=state[i].copy(),state[j].copy();state[i]=c*x-s*y;state[j]=s*x+c*y
    return state

def main():
    specs={}
    for name,U,M in [('D3Q19',HYDRO,M19),('D3Q7',PHASE,M7)]:
        s=manifest(U);A=np.eye(U.dim);A[:U.q,:U.q]=M;s['independent_matrix_maxabs']=float(abs(independent(s)-A).max());assert s['independent_matrix_maxabs']<1e-12;specs[name]=s
    (OUT/'circuit_manifest.json').write_text(json.dumps(specs,indent=2)+'\n')
    print({k:v['independent_matrix_maxabs'] for k,v in specs.items()})
if __name__=='__main__':main()
