"""Verify the wheel outside the code tree against independently generated populations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

from milestone38.dam_break import write_status
from milestone38.integer_check import block_reference
from milestone38.validation import fixture
from qlbm.multiphase import Physics, build, quantize
from .reference import advance


def verify(installation, wheel):
    cfg=Physics(gravity=0);shape=(2,4,4);k=48;n=4
    initial=fixture("random",shape);ticks=quantize(initial,k);ref=ticks/(1<<k)
    t=build(shape,cfg,k,phase_momentum="donor")
    for _ in range(n):
        ticks,_=block_reference(t,ticks)
        ref,_=advance(ref,cfg,scheme="donor")
    with tempfile.TemporaryDirectory() as folder:
        directory=Path(folder);np.save(directory/"initial.npy",initial)
        script="""
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
import numpy as np
from qlbm import multiphase
assert Path(multiphase.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
kw=dict(config=multiphase.Physics(gravity=0),k=48,share_faces=True,recycle_workspace=True,
        phase_momentum='donor',compact_arithmetic=True,storage='budgeted')
initial=np.load('initial.npy')
actual=multiphase.evolve(initial,4,**kw)
flux=multiphase.evolve(initial,4,flux_plane=('x',1),**kw)
assert not any('quantum_dam_break' in m or m.startswith(('milestone','phase_flux_momentum')) for m in sys.modules)
np.savez('result.npz',ticks=np.rint(actual*(1<<48)).astype(np.int64),flux=flux)
"""
        subprocess.run([sys.executable,"-I","-c",script,str(installation.resolve())],cwd=directory,check=True)
        with np.load(directory/"result.npz",allow_pickle=False) as record:
            np.testing.assert_array_equal(record["ticks"],ticks)
            # Difference of a streamed plus/minus pair on opposite sides of x=1.
            flux=int(ticks[20,:,:,2].sum()-ticks[21,:,:,1].sum())
            assert int(record["flux"])==flux
    return dict(status="passed",package_sha256=sha256(wheel.read_bytes()).hexdigest(),steps=n,shape_zyx=list(shape),
                integer_population_words=ticks.size,integer_disagreements=0,independent_floating_max_abs=float(abs(ticks/(1<<k)-ref).max()),
                flux_ticks=flux,experiments_required_at_runtime=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("installation",type=Path);p.add_argument("wheel",type=Path);p.add_argument("report",type=Path)
    args=p.parse_args();write_status(args.report,verify(args.installation,args.wheel))
