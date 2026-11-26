"""Logical ASAP schedule depth; no native decomposition or fault-tolerant estimate."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from milestone34.arithmetic import Equilibrium
import numpy as np
OUT=Path(__file__).parent/'results'
def depth(g,n):
    last=np.zeros(n,np.int64)
    for t,a,b in g.tolist():
        wires=[q for q in (t,a,b) if q>=0];d=max(int(last[q]) for q in wires)+1
        for q in wires:last[q]=d
    return int(last.max())
def main():
    result={}
    for name,phase in [('D3Q19',False),('D3Q7',True)]:
        r={}
        for mode,compact in [('reference',False),('compact',True)]:
            q=Equilibrium(40,phase,compact);r[mode]=dict(**q.resources(),logical_asap_depth=depth(q.gates,q.nqubits))
        result[name]=r
    result['scope']='ASAP scheduling preserves the order of gates sharing any qubit; unit duration per X/CX/CCX; no connectivity routing, transpilation, fault tolerance or hardware timing.'
    (OUT/'resource_depth.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
