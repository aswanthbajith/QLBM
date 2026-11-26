"""Run the calibrated M36 model and publish a complete output generation."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from uuid import uuid4

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from milestone21.solver import hydrostatic
from milestone25.scaling import nominal, si_mapping
from milestone26.capture import derive, wall_metrics
from milestone26.export import write_series
from milestone27.solver import ThreeDDamBreak
from milestone36.solver import PolynomialDamBreak

OUT = Path(__file__).parent / 'results'


def config(refine=1., H_m=.1):
    c = json.loads((OUT.parent.parent / 'milestone29/results/report.json').read_text())['configuration']
    c['shape'] = tuple(int(n * refine) for n in c['shape'])
    for key in ('H', 'reservoir_width', 'xi'):
        c[key] *= refine
    c['gravity'] /= refine
    c['steps'] = int(c['steps'] * refine)
    c['tau_phase'] = .5 + (c['tau_phase'] - .5) * refine
    si = si_mapping(c, H_m=H_m)
    c.update(nu_liquid=si['target_nu_lu'], sigma=si['target_sigma_lu'], refine=refine)
    return c, si_mapping(c, H_m=H_m)


def write_report(out, report):
    with tempfile.NamedTemporaryFile('w', dir=out, delete=False) as stream:
        name = stream.name
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            os.unlink(name)
            raise
    os.replace(name, out / 'report.json')


def simulate(mode, c, si, horizon, solver_type, stage, progress):
    shape = c['shape']
    parameters = {k: c[k] for k in ('shape', 'gravity', 'nu_liquid', 'sigma', 'xi', 'tau_phase')}
    reference = ThreeDDamBreak(**parameters)
    model = solver_type(**parameters, k=40) if mode == 'gate' else reference
    z, y, x = np.indices(shape, dtype=float) + .5
    distance = np.maximum.reduce([x - shape[2]*.33, z - shape[0]*.65, abs(y-shape[1]/2)-c['reservoir_width']/2])
    initial = .5 * (1 - np.tanh(distance / (1.5*c['refine'])))
    f, h = reference.initialize(initial, hydrostatic(initial, reference.mat(initial)[0], c['gravity']))
    model.set_hydrostatic_background(np.broadcast_to(initial.mean((1, 2), keepdims=True), shape))
    mass, material = h.sum(), reference.mat(initial)[0].sum()
    rows, fields, steps, wall, wall_alpha = [], {}, [], [], []
    stride = max(1, int(64 * c['refine']))
    for t in range(horizon+1):
        progress['attempted_step'] = t + (t < horizon and mode == 'gate')
        if mode == 'gate' and t < horizon:
            fn, hn = model.step(f, h, mode)
            a, rho, mu, _, p, u, *_ = model.last_details
        elif mode == 'gate':
            (a, rho, mu, _, p, u, *_), _ = model.decode_details(f, h)
        else:
            a, rho, mu, _, p, u, *_ = model.decode(f, h)
        speed = float(np.linalg.norm(u, axis=0).max())
        raw = h.sum(0)
        if not all(np.isfinite(array).all() for array in (f, h, a, rho, mu, p, u)):
            raise FloatingPointError(f'non-finite state at step {t}')
        if speed > .1:
            raise FloatingPointError(f'speed guard exceeded at step {t}: {speed}')
        wet = a >= .5
        body, floor, left = np.argwhere(wet), np.argwhere(wet[0]), np.argwhere(wet[:, :, 0])
        wall.append(p[:, :, -1].copy())
        wall_alpha.append(a[:, :, -1].copy())
        row = dict(step=t, t_star=float(t*np.sqrt(c['gravity']/c['H'])), time_s=t*si['dt_s'],
                   front=float(body[:, 2].max()+1) if body.size else 0.,
                   floor_width=float(np.ptp(floor[:, 0])+1) if floor.size else 0.,
                   left_height=float(left[:, 0].max()+1) if left.size else 0.,
                   com_x=float((a*x).sum()/a.sum()), com_z=float((a*z).sum()/a.sum()),
                   speed=speed, phase_relative_error=float(abs(h.sum()-mass)/mass),
                   material_relative_error=float(abs(rho.sum()-material)/material),
                   min_alpha=float(raw.min()), max_alpha=float(raw.max()), max_abs_uy=float(abs(u[1]).max()),
                   **wall_metrics(a, p, wall[0]))
        if not all(np.isfinite(list(row.values()))):
            raise FloatingPointError(f'non-finite diagnostic at step {t}')
        rows.append(row)
        progress['steps'] = t
        if t % stride == 0 or t == horizon:
            steps.append(t)
            for name, value in derive(a, rho, mu, p, u).items():
                fields.setdefault(name, []).append(value.copy())
            print(mode, c['refine'], t, 'front', row['front'], 'speed', speed, flush=True)
        if t < horizon:
            progress['attempted_step'] = t+1
            if mode == 'gate':
                f, h = fn, hn
            else:
                f, h = model.step(f, h, mode)
    data = {k: np.stack(v) for k, v in fields.items()}
    wall, wall_alpha = np.stack(wall), np.stack(wall_alpha)
    np.savez_compressed(stage/'fields.npz', steps=steps, wall_pressure=wall, wall_alpha=wall_alpha, **data)
    np.savez_compressed(stage/'final_populations.npz', f=f, h=h)
    with (stage/'history.csv').open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if mode == 'gate':
        write_series(stage, data, steps, c)
    contact = np.flatnonzero(wall_alpha.max((1, 2)) >= .5)
    peak = np.unravel_index(np.argmax(wall), wall.shape)
    return dict(nominal=nominal(c), initial=rows[0], final=rows[-1],
                max_speed_all_steps=max(q['speed'] for q in rows),
                max_phase_relative_error=max(q['phase_relative_error'] for q in rows),
                max_material_relative_error=max(q['material_relative_error'] for q in rows),
                min_alpha=min(q['min_alpha'] for q in rows), max_alpha=max(q['max_alpha'] for q in rows),
                first_wall_wetting_step=int(contact[0]) if len(contact) else None,
                peak_wall_pressure=float(wall[peak]), peak_wall_pressure_index=list(map(int, peak)),
                pressure_definition='Cell-centred gauge pressure, not validated wall traction')


def archive_previous(out, previous_report):
    """Keep prior scientific outputs together and remove stale files from the active run."""
    names = ('fields.npz', 'final_populations.npz', 'history.csv', 'vtk', 'dam_break.pvd',
             'interface_fields.npz', 'interface_vtk', 'interface.pvd')
    files = [out/name for name in names if (out/name).exists()]
    if not files and previous_report is None:
        return
    previous = out/'previous_runs'/uuid4().hex
    previous.mkdir(parents=True)
    if previous_report is not None:
        (previous/'report.json').write_bytes(previous_report)
    for file in files:
        os.replace(file, previous/file.name)


def run(mode, refine=1., H_m=.1, max_steps=None, solver_type=PolynomialDamBreak, output_root=OUT):
    if mode not in ('gate', 'reference') or not np.isfinite(refine) or refine <= 0:
        raise ValueError('invalid run mode or refinement')
    name = f'{mode}_{refine:g}' + (f'_prefix_{max_steps}' if max_steps is not None else '')
    out = Path(output_root) / name
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'another run is active in {out}') from exc
        start = time.monotonic()
        report = dict(mode=mode, run_id=uuid4().hex, status='running', steps=0)
        manifest = out/'report.json'
        previous = manifest.read_bytes() if manifest.exists() else None
        write_report(out, report)
        progress = dict(steps=0, attempted_step=0)
        try:
            archive_previous(out, previous)
            c, si = config(refine, H_m)
            horizon = c['steps'] if max_steps is None else max_steps
            if not isinstance(horizon, (int, np.integer)) or not 0 < horizon <= c['steps']:
                raise ValueError('step limit outside configured duration')
            report.update(configuration=c, SI=si, requested_steps=int(horizon))
            with tempfile.TemporaryDirectory(dir=out.parent, prefix=f'.{name}-') as temporary:
                stage = Path(temporary)
                details = simulate(mode, c, si, int(horizon), solver_type, stage, progress)
                for src in list(stage.iterdir()):
                    dest = out/src.name
                    os.replace(src, dest)
            status = 'completed' if horizon == c['steps'] else 'prefix_completed'
            report.update(details, status=status, steps=int(horizon), elapsed_seconds=time.monotonic()-start)
            write_report(out, report)
        except BaseException as exc:
            report.update(progress, status='failed', error_type=type(exc).__name__, error=str(exc),
                          elapsed_seconds=time.monotonic()-start)
            try:
                write_report(out, report)
            except OSError as manifest_error:
                exc.add_note(f'Failed to publish failure metadata: {manifest_error}')
            raise
        return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['gate', 'reference'])
    parser.add_argument('--refine', type=float, default=1.)
    parser.add_argument('--height', type=float, default=.1)
    parser.add_argument('--max-steps', type=int)
    args = parser.parse_args()
    run(args.mode, args.refine, args.height, args.max_steps)
