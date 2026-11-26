"""Logical dependency depth; no native routing or physical timing estimate."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from milestone35.arithmetic import Stencil
from milestone34.resource_depth import depth
OUT=Path(__file__).parent/'results'
result={}
for name,lap in [('gradient_laplacian',True),('gradient',False)]:
    result[name]={}
    for tag,compact in [('reference',False),('compact',True)]:
        q=Stencil(48,lap,compact);result[name][tag]=dict(**q.resources(),logical_asap_depth=depth(q.gates,q.nqubits))
result['scope']='Unit-duration logical X/CX/CCX, dependency schedule only. No transpilation, routing, memory access or state preparation.'
(OUT/'resource_depth.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
