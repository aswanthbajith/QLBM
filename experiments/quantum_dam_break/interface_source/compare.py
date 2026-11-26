"""Compare saved candidate fields and all recorded front and width measurements."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

def compare(candidate, baseline):
    summary=json.loads((candidate/'report.json').read_text())
    requested=summary['configuration']['steps']
    if summary['status'] not in ('completed','prefix_completed'):
        raise AssertionError(summary['status'])
    with np.load(candidate/'fields.npz') as now,np.load(baseline/'fields.npz') as old:
        steps=now['steps']
        assert summary['steps']==steps[-1]
        indices=np.searchsorted(old['steps'],steps)
        assert np.array_equal(old['steps'][indices],steps)
        diffs={field:float(abs(now[field]-old[field][indices]).max())
               for field in ('alpha','pressure','velocity')}
        assert max(diffs.values())<1e-8
        assert np.array_equal(now['alpha']>=.5,old['alpha'][indices]>=.5)
    with (candidate/'history.csv').open() as cf,(baseline/'history.csv').open() as bf:
        candidate_rows=list(csv.DictReader(cf))
        baseline_rows=list(csv.DictReader(bf))
    for t,row in enumerate(candidate_rows):
        for field in ('step','front','floor_width','left_height'):
            assert row[field]==baseline_rows[t][field]
    assert len(candidate_rows)==int(steps[-1])+1
    assert summary['max_phase_relative_error']<1e-10
    return dict(completed_steps=int(steps[-1]),full_horizon=requested,
                snapshot_steps=steps.tolist(),max_abs_difference=diffs,
                max_phase_relative_error=summary['max_phase_relative_error'],
                all_geometry_histories_agree=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('candidate',type=Path)
    parser.add_argument('baseline',type=Path)
    args=parser.parse_args()
    print(json.dumps(compare(args.candidate,args.baseline),indent=2))
