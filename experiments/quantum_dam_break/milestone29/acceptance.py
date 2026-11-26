"""Acceptance gate for further quantum conversions. Numerical regression only."""
from pathlib import Path
import csv,json
import numpy as np
OUT=Path(__file__).parent/'results';BASE=OUT.parent.parent/'milestone27/results/gate'

def main():
    r=json.loads((OUT/'report.json').read_text());old=json.loads((BASE/'report.json').read_text());q=np.load(OUT/'fields.npz');b=np.load(BASE/'fields.npz');m=json.loads((OUT/'audit.json').read_text());h=list(csv.DictReader((OUT/'history.csv').open()));o=list(csv.DictReader((BASE/'history.csv').open()));err=r['max_snapshot_errors'];metrics=('front','floor_width','left_height');metrics_diff={k:max(abs(float(a[k])-float(c[k])) for a,c in zip(h,o)) for k in metrics}
    checks={
        'complete_same_time_horizon':r['steps']==old['steps']==1280 and len(h)==len(o)==1281 and [int(a['step']) for a in h]==[int(a['step']) for a in o],
        'identical_snapshots':np.array_equal(q['steps'],b['steps']) and len(q['steps'])==21,
        'same_configuration':r['configuration']==old['configuration'],
        'phase_rmse_below_1e-7':err['alpha_rmse']<1e-7,
        'velocity_max_error_below_1e-7':err['velocity_maxabs']<1e-7,
        'density_max_error_below_1e-7':err['rho_maxabs']<1e-7,
        'viscosity_max_error_below_1e-9':err['mu_maxabs']<1e-9,
        'pressure_max_error_below_1e-7':err['pressure_maxabs']<1e-7,
        'population_max_error_below_1e-7':max(r['final_population_maxabs'].values())<1e-7,
        'no_snapshot_wet_mask_disagreement':err['wet_cell_disagreements']==0,
        'front_height_width_agreement_all_steps':all(v==0 for v in metrics_diff.values()),
        'raw_phase_conservation_below_1e-10':r['max_raw_phase_relative_error']<1e-10,
        'decoded_phase_conservation_below_1e-8':r['max_decoded_phase_relative_error']<1e-8,
        'phase_bounded_at_1e-10_tolerance':r['max_phase_bound_violations']==0,
        'frozen_reference_exact':m['hydrostatic_cache']['M29']['frozen_step_population_error']==0,
        'all_tested_integer_oracles_exact':all(x['integer_errors']==0 for x in m['precision'])}
    checks={k:bool(v) for k,v in checks.items()};report={'checks':checks,'passed':all(checks.values()),'max_geometry_metric_differences':metrics_diff,'scope':'Matched numerical benchmark, not laboratory validation or hardware execution.'};(OUT/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report['passed']
if __name__=='__main__':sys_exit=0 if main() else 1;raise SystemExit(sys_exit)
