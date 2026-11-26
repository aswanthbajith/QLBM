"""Strict numerical replacement acceptance against M30 gate and reference.
M30's independent physical failures are inherited; no new physical claim.
"""
from pathlib import Path
import json,csv,numpy as np
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone30/results'

def main():
    q=json.loads((OUT/'gate_1/report.json').read_text());m30=json.loads((BASE/'acceptance.json').read_text());a=json.loads((OUT/'audit.json').read_text());d=np.load(OUT/'gate_1/fields.npz');f=np.load(OUT/'gate_1/final_populations.npz');qhist=np.genfromtxt(OUT/'gate_1/history.csv',delimiter=',',names=True);comparisons={}
    for mode in ('gate','reference'):
        p=BASE/f'{mode}_1';r=np.load(p/'fields.npz');rf=np.load(p/'final_populations.npz');h=np.genfromtxt(p/'history.csv',delimiter=',',names=True);br=json.loads((p/'report.json').read_text());assert np.array_equal(d['steps'],r['steps']);assert np.array_equal(qhist['step'],h['step']);assert br['configuration']==q['configuration'];errs={}
        for k in ('alpha','rho','mu','velocity','pressure','jz','speed','dynamic_pressure'):
            v=d[k]-r[k];errs[k]={'maxabs':float(abs(v).max()),'max_snapshot_rmse':float(np.sqrt(np.mean(v*v,axis=tuple(range(1,v.ndim)))).max())}
        dif={k:float(abs(qhist[k]-h[k]).max()) for k in ('front','floor_width','left_height','com_x','com_z','speed')};wet=int(np.count_nonzero((d['alpha']>=.5)!=(r['alpha']>=.5)));pop={k:float(abs(f[k]-rf[k]).max()) for k in ('f','h')};comparisons[mode]=dict(errors=errs,history_maxabs=dif,wet_disagreements=wet,population_maxabs=pop)
    g=comparisons['gate'];r=comparisons['reference'];selected=next(v for v in a['precision'] if v['k']==40)
    checks=dict(complete_trajectory=q['status']=='completed' and q['steps']==1280 and len(qhist)==1281 and len(d['steps'])==21,all_integer_checks_exact=all(x['integer_mismatches']==0 for x in a['precision']),relative_nu_error_below_1e_4=selected['max_relative_nu_error']<1e-4,phase_bounded=q['min_alpha']>=-1e-10 and q['max_alpha']<=1+1e-10,phase_conservation=q['max_phase_relative_error']<1e-9,matched_gate_phase_rmse_below_1e_7=g['errors']['alpha']['max_snapshot_rmse']<1e-7,matched_gate_velocity_error_below_1e_7=g['errors']['velocity']['maxabs']<1e-7,matched_gate_pressure_error_below_1e_9=g['errors']['pressure']['maxabs']<1e-9,matched_gate_population_error_below_1e_7=max(g['population_maxabs'].values())<1e-7,matched_gate_wet_masks=g['wet_disagreements']==0,matched_gate_geometry_metrics=all(g['history_maxabs'][k]==0 for k in ('front','floor_width','left_height')),reference_phase_rmse_below_1e_6=r['errors']['alpha']['max_snapshot_rmse']<1e-6,reference_wet_masks=r['wet_disagreements']==0)
    report=dict(numerical_checks={k:bool(v) for k,v in checks.items()},numerical_pass=all(checks.values()),comparisons=comparisons,physical_checks_inherited=m30['physical_checks'],physical_pass=False,scope='Numerical equivalence only. Physical acceptance failures from M30 remain unresolved. Gate arithmetic evaluated on classical computer; no hardware execution.')
    (OUT/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report['numerical_pass']
if __name__=='__main__':raise SystemExit(0 if main() else 1)
