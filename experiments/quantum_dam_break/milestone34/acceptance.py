"""Strict original-grid matched full trajectory acceptance (not physical validation)."""
from pathlib import Path
import json,numpy as np
OUT=Path(__file__).parent/'results';ROOT=OUT.parent.parent

def main():
    if not (OUT/'gate_1/report.json').is_file():raise SystemExit('Full replay missing: run.py gate must complete before acceptance')
    q=json.loads((OUT/'gate_1/report.json').read_text());a=json.loads((OUT/'audit.json').read_text());old=json.loads((ROOT/'milestone33/results/acceptance.json').read_text());d=np.load(OUT/'gate_1/fields.npz');f=np.load(OUT/'gate_1/final_populations.npz');h=np.genfromtxt(OUT/'gate_1/history.csv',delimiter=',',names=True);comps={}
    for mode,path in [('M33_gate',ROOT/'milestone33/results/gate_1'),('M30_reference',ROOT/'milestone30/results/reference_1')]:
        r=np.load(path/'fields.npz');rf=np.load(path/'final_populations.npz');rh=np.genfromtxt(path/'history.csv',delimiter=',',names=True);br=json.loads((path/'report.json').read_text());assert np.array_equal(d['steps'],r['steps']);assert np.array_equal(h['step'],rh['step']);assert br['configuration']==q['configuration'];errs={}
        for key in ('alpha','rho','mu','velocity','pressure','jz','speed','dynamic_pressure','wall_pressure','wall_alpha'):
            v=d[key]-r[key];errs[key]={'maxabs':float(abs(v).max()),'max_snapshot_rmse':float(np.sqrt(np.mean(v*v,axis=tuple(range(1,v.ndim)))).max())}
        comps[mode]=dict(errors=errs,history_maxabs={k:float(abs(h[k]-rh[k]).max()) for k in ('front','floor_width','left_height','com_x','com_z','speed')},wet_disagreements=int(np.count_nonzero((d['alpha']>=.5)!=(r['alpha']>=.5))),population_maxabs={k:float(abs(f[k]-rf[k]).max()) for k in ('f','h')})
    g=comps['M33_gate'];r=comps['M30_reference'];checks=dict(complete_trajectory=q['status']=='completed' and q['steps']==1280 and len(h)==1281 and len(d['steps'])==21,equilibrium_audit=all(x['exact_integer'] for x in a) and max(next(x['maxabs'] for x in a if x['bits']==40).values())<2e-12,phase_bounded=q['min_alpha']>=-1e-10 and q['max_alpha']<=1+1e-10,phase_conservation=q['max_phase_relative_error']<1e-9,matched_gate_phase_rmse=g['errors']['alpha']['max_snapshot_rmse']<1e-7,matched_gate_velocity=g['errors']['velocity']['maxabs']<1e-7,matched_gate_pressure=g['errors']['pressure']['maxabs']<1e-9,matched_gate_population=max(g['population_maxabs'].values())<1e-7,matched_gate_wet_masks=g['wet_disagreements']==0,matched_gate_geometry=all(g['history_maxabs'][k]==0 for k in ('front','floor_width','left_height')),reference_phase_rmse=r['errors']['alpha']['max_snapshot_rmse']<1e-6,reference_wet_masks=r['wet_disagreements']==0)
    checks['independent_sparse_inverse']=all(x['exact_inverse'] and x['expected_basis_mapping'] and x['complex_amplitude_max_error']==0 for x in json.loads((OUT/'sparse_audit.json').read_text()).values())
    checks['compact_integer_equivalence']=all(x['exact_equal'] for x in json.loads((OUT/'compact_audit.json').read_text()).values())
    checks['endpoint_step_agreement']=all(max(x['hydro_population_maxabs'],x['phase_population_maxabs'])<1e-10 and x['wet_disagreements']==0 for x in json.loads((OUT/'state_audit.json').read_text()))
    report=dict(numerical_checks={k:bool(v) for k,v in checks.items()},numerical_pass=all(checks.values()),comparisons=comps,physical_checks_inherited=old['physical_checks_inherited'],physical_pass=False,scope='Numerical equivalence only. Physical validation failures inherited. Host input preparation and output readout remain classical. No QPU.')
    (OUT/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report['numerical_pass']
if __name__=='__main__':raise SystemExit(0 if main() else 1)
