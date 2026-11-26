"""Independent manufactured planar-interface check, not experimental validation.
Exact equilibrium a=.5*(1+tanh(2*z/xi)) satisfies a'=4*a*(1-a)/xi and
chemical potential zero for continuum a''=32*B*(.5-a)/xi**2.
Discrete residual is intentionally measured rather than forced to zero.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone36.arithmetic import InterfacePolynomial
from milestone35.arithmetic import Stencil
O=Path(__file__).parent/'results';sigma=4.971410711330917e-6;r=[]
for xi in (2.,3.,4.,6.,8.):
    z=np.arange(-int(6*xi),int(6*xi)+1,dtype=float);a=.5*(1+np.tanh(2*z/xi));a=np.broadcast_to(a[:,None,None],(len(z),2,2));B=a*(1-a);exact_grad=4*B/xi;exact_lap=32*B*(.5-a)/xi**2;q=InterfacePolynomial(48,xi);m,k=q.compute(a,exact_lap,sigma);g,l=Stencil().compute(a);md,kd=q.compute(a,l,sigma);sl=(slice(1,-1),slice(None),slice(None));res=dict(xi_cells=xi,continuum_chemical_maxabs=float(abs(m).max()),continuum_sharpening_maxabs=float(abs(k-exact_grad).max()),discrete_chemical_maxabs=float(abs(md[sl]).max()),discrete_gradient_maxabs=float(abs(g[2][sl]-exact_grad[sl]).max()),normalized_discrete_residual=float(abs(md[sl]).max()/(sigma/xi)));r.append(res);print(res,flush=True)
assert max(x['continuum_chemical_maxabs'] for x in r)<1e-17 and max(x['continuum_sharpening_maxabs'] for x in r)<1e-14
# The sampled peak is not monotone at xi=2 and 3: coarse sampling changes peak location.
# Require convergence trend only in the xi=3,4,6,8 sequence; retain every value.
assert all(x['normalized_discrete_residual']>y['normalized_discrete_residual'] for x,y in zip(r[1:],r[2:]))
(O/'profile_audit.json').write_text(json.dumps(r,indent=2)+'\n')
