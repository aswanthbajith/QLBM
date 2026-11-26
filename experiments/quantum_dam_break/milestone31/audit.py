"""Independent big-integer and floating reference; test actual pure and mixed materials."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone30.run import config
from milestone31.arithmetic import JointDerived,Derived
from milestone28.arithmetic import JointMacros
OUT=Path(__file__).parent/'results'

def main():
    c,_=config();rng=np.random.default_rng(31);a=np.r_[0.,1.,np.geomspace(1e-10,1,512),rng.uniform(0,1,512)];p=rng.uniform(-.1,.1,len(a));r=1/(998/1.2)+(1-1/(998/1.2))*a;m=c['nu_liquid']*(.018+.982*a);ref=np.column_stack([r*p/3,m/r,2*r/(r+6*m)])
    data=[]
    for k in (24,32,40,48):
        S=1<<k;q=JointDerived(k,998/1.2,.001/.000018,c['nu_liquid']);v=np.zeros((len(a),26),np.int64);v[:,0]=np.rint(p*S).astype(np.int64);v[:,19]=np.rint(a*S).astype(np.int64)
        o=q.evaluate(v);exact=q.derived.reference(o[:,[1,5,6]]);base=q.macros.evaluate(v);assert np.array_equal(base,o[:,:7]);integer_errors=int(np.count_nonzero(o[:,7:]!=exact));assert integer_errors==0
        x=o[:,7:]/S;x[:,0]/=3;raw=o[:,[1,5,6]]/S;P,R,M=raw.T;encoded=np.column_stack([P*R/3,M/R,2*R/(R+6*M)]);e=x-ref;ee=x-encoded
        data.append(dict(k=k,samples=len(v),integer_mismatches=integer_errors,continuous_maxabs=dict(zip(['pressure','nu','rate'],abs(e).max(0).tolist())),max_relative_nu_error=float(np.max(abs(e[:,1]/ref[:,1]))),air_relative_nu_error=float(abs(e[0,1]/ref[0,1])),water_relative_nu_error=float(abs(e[1,1]/ref[1,1])),encoded_input_maxabs=dict(zip(['pressure','nu','rate'],abs(ee).max(0).tolist())),resources=q.resources(),derived_resources=q.derived.resources()))
    result=dict(precision=data,scope='Exact reversible gate oracle for quantized inputs, not a full quantum fluid timestep. Continuous reference includes M28 input/material quantization. No shot noise or hardware execution.')
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
