"""Summarize and plot the completed grid and stress investigations."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent/'results'


def main():
    reports = [json.loads(p.read_text()) for p in OUT.glob('grid_*/report.json')]
    reports.sort(key=lambda r: r['scale'])
    histories = []
    for report in reports:
        with (OUT/f"grid_{report['scale']:g}"/'history.csv').open() as stream:
            histories.append(list(csv.DictReader(stream)))
    times = [set(round(float(row['time_s']), 12) for row in h) for h in histories]
    common_time = max(set.intersection(*times))
    common = []
    for report, history in zip(reports, histories):
        row = next(row for row in history if round(float(row['time_s']), 12) == common_time)
        common.append(dict(scale=report['scale'], shape_xyz=list(reversed(report['shape_zyx'])),
            completed_step=report['completed_step'], status=report['status'],
            last_time_s=report['final']['time_s'], peak_alpha=report['final']['peak_alpha'],
            common_time_s=float(row['time_s']), front_H=float(row['front_interp_H']),
            com_z_H=float(row['com_z_H'])))
    differences = [dict(scales=[a['scale'], b['scale']],
                       front_relative_difference=abs(a['front_H']/b['front_H']-1),
                       com_z_relative_difference=abs(a['com_z_H']/b['com_z_H']-1))
                   for a, b in zip(common, common[1:])]
    summary = dict(common_time_s=common_time, requested_duration_s=reports[0]['SI']['duration_s'],
        grids=common, adjacent_differences=differences, converged=False,
        interpretation='The three finest grids cross the existing speed guard before the target time. '
        'Shared-time centre-of-mass values change direction with refinement.')
    (OUT/'grid_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')

    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.titleweight':'bold'})
    fig, axes = plt.subplots(2,2,figsize=(11.5,7.7))
    colors = ['#555c63','#a8744b','#086a65','#35a49b','#546ab5','#842d52']
    for rep, history, color in zip(reports, histories, colors):
        t = np.array([float(row['time_s']) for row in history])
        name = ' × '.join(str(n) for n in reversed(rep['shape_zyx']))
        for ax, key in zip(axes[:,0], ('front_interp_H','com_z_H')):
            y = [float(row[key]) for row in history]
            ax.plot(t,y,label=name,color=color,lw=1.8)
            if rep['status'] != 'completed':
                ax.plot(t[-1],y[-1],marker='x',color=color,ms=8,mew=2)
        axes[1,0].set_xlabel('Physical time (s)')
    axes[0,0].set(title='Six matched grids',ylabel='Interpolated front / initial height')
    axes[0,0].legend(frameon=False, fontsize=8, ncol=2,loc='upper left')
    axes[1,0].set(title='Vertical centre of mass',ylabel='Centre of mass / initial height')
    axes[1,0].text(.02,.06,'×  Existing speed guard reached',transform=axes[1,0].transAxes,fontsize=9)
    stress = np.genfromtxt(OUT/'interfacial_stress.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    for variant,color,label in [('legacy','#086a65','Current closure'),
                                 ('face_harmonic','#546ab5','Harmonic-face candidate'),
                                 ('face_arithmetic','#a8744b','Arithmetic-face candidate')]:
        data = stress[stress['closure'] == variant]
        axes[0,1].plot(data['n'],100*data['velocity_relative_l2'],'o-',color=color,label=label)
        axes[1,1].plot(data['n'],100*data['jump_over_lower_wall'],'o-',color=color)
    axes[0,1].set(title='Sharp two-layer channel',ylabel='Velocity profile error (%)')
    axes[0,1].legend(frameon=False,fontsize=8)
    axes[1,1].set(title='Shear-stress transmission',ylabel='Stress jump / lower-wall stress (%)',
                  xlabel='Channel height (cells)')
    for ax in axes.ravel():
        ax.grid(alpha=.18)
    fig.tight_layout(pad=2)
    fig.savefig(OUT/'physics_investigation.png',dpi=180)
    plt.close(fig)
    fig, grid_axes = plt.subplots(1,2,figsize=(8.5,3.8))
    for rep, history, color in zip(reports, histories, colors):
        t = np.array([float(row['time_s']) for row in history])
        name = ' × '.join(str(n) for n in reversed(rep['shape_zyx']))
        for ax, key in zip(grid_axes, ('front_interp_H','com_z_H')):
            y = [float(row[key]) for row in history]
            ax.plot(t,y,label=name,color=color,lw=1.8)
            if rep['status'] != 'completed':
                ax.plot(t[-1],y[-1],marker='x',color=color,ms=8,mew=2)
            ax.set_xlabel('Physical time (s)')
            ax.grid(alpha=.18)
    grid_axes[0].set_title('Water-front position')
    grid_axes[0].set_ylabel('Front / initial height')
    grid_axes[0].legend(frameon=False,fontsize=7.5)
    grid_axes[1].set_title('Vertical centre of mass')
    grid_axes[1].set_ylabel('Centre of mass / initial height')
    grid_axes[1].text(.03,.06,'×  Speed guard reached',transform=grid_axes[1].transAxes,fontsize=8)
    fig.tight_layout(pad=1.5)
    fig.savefig(OUT/'grid_diagnostics.png',dpi=200)
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
