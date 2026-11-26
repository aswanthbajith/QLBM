"""Compare fixed-point gates with independent floating physics and exact integers.
Sampling includes signed accelerations, zero, both signs of gravity, and near cancellation.
"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from milestone32.arithmetic import Force
from milestone21.solver import C19,W19,CS2
from milestone30.run import config
OUT=Path(__file__).parent/'results'
def main():
    c,_=config();g=c['gravity'];rng=np.random.default_rng(320);n=2048;j=rng.uniform(-.09,.09,(n,3));a=rng.uniform(-.005,.005,(n,3));v=rng.uniform(-.001,.001,(n,3));j[0]=a[0]=v[0]=0;a[1]=[0,0,g];v[2]=-a[2];a[2,2]+=g;data=[]
    af=a.copy();af[:,2]-=g;pred=j+af/2;at=af+v;u=j+at/2;src=(at@C19.T)*(W19/CS2)
    for k in (24,32,40,48):
        S=1<<k;q=Force(k,g);r=Force(k);x=np.rint(np.column_stack([j,a])*S).astype(np.int64);o=q.evaluate(x);b=np.column_stack([x[:,:3],o[:,:3],np.rint(v*S).astype(np.int64)]);p=r.evaluate(b)
        em=int(np.count_nonzero(o!=q.reference(x))+np.count_nonzero(p!=r.reference(b)));assert em==0
        assert np.all(p[:,6:].sum(1)==0) and np.array_equal(p[:,6:]@C19,12*p[:,:3])
        data.append(dict(k=k,samples=n,integer_mismatches=em,max_gravity_acceleration_error=float(abs(o[:,:3]/S-af).max()),max_predictor_error=float(abs(o[:,3:]/(2*S)-pred).max()),max_total_acceleration_error=float(abs(p[:,:3]/S-at).max()),max_corrected_velocity_error=float(abs(p[:,3:6]/(2*S)-u).max()),max_source_error=float(abs(p[:,6:]/(12*S)-src).max()),source_mass_moment_exact=True,source_first_moment_exact=True,predictor_resources=q.resources(),corrector_resources=r.resources()))
    (OUT/'audit.json').write_text(json.dumps(dict(precision=data,scope='Manufactured signed input range, exact integer reference and floating-point evaluation; not hardware execution'),indent=2)+'\n');print(json.dumps(data,indent=2))
if __name__=='__main__':main()
