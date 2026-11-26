"""Matched-physical-time dam-break refinement, using the production classical path."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from milestone21.solver import hydrostatic
from milestone27.solver import ThreeDDamBreak
from milestone36.run import config


def front_position(alpha, threshold=0.5):
    """Farthest line crossing in cell-centre coordinates. Wall contact censors the front."""
    nz, ny, nx = alpha.shape
    if np.any(alpha[:, :, -1] >= threshold):
        return float(nx), True
    wet = alpha >= threshold
    if not wet.any():
        return 0.0, False
    z, y = np.where(wet.any(axis=2))
    x = nx - 1 - np.argmax(wet[z, y, ::-1], axis=1)
    left, right = alpha[z, y, x], alpha[z, y, x + 1]
    edge = x + 0.5 + (left - threshold) / (left - right)
    return float(edge.max()), False


def run_grid(scale, output):
    c, si = config(scale)
    grid = c['shape']
    z, y, x = np.indices(grid, dtype=float) + 0.5
    dist = np.maximum.reduce([x - grid[2] * .33, z - grid[0] * .65,
                              abs(y - grid[1] / 2) - c['reservoir_width'] / 2])
    initial = .5 * (1 - np.tanh(dist / (1.5 * scale)))
    model = ThreeDDamBreak(**{key: c[key] for key in ('shape', 'gravity', 'nu_liquid', 'sigma', 'xi', 'tau_phase')})
    f, h = model.initialize(initial, hydrostatic(initial, model.mat(initial)[0], c['gravity']))
    model.set_hydrostatic_background(np.broadcast_to(initial.mean((1, 2), keepdims=True), grid))
    initial_mass = h.sum()
    stride = round(64 * scale)
    rows = []
    status = 'completed'
    peak = 0.0
    for step in range(c['steps'] + 1):
        alpha, _, _, _, _, velocity, *_ = model.decode(f, h)
        velocity_magnitude = np.linalg.norm(velocity, axis=0)
        speed = float(velocity_magnitude.max())
        peak = max(peak, speed)
        guard = not np.isfinite(speed) or speed > .1
        if step % stride == 0 or step == c['steps'] or guard:
            front, at_wall = front_position(alpha)
            wet_x = np.flatnonzero((alpha >= .5).any(axis=(0, 1)))
            iz, iy, ix = np.unravel_index(np.argmax(velocity_magnitude), grid)
            rows.append(dict(peak_x=int(ix), peak_y=int(iy), peak_z=int(iz), peak_alpha=float(alpha[iz,iy,ix]),
                             max_speed_bulk_liquid=float(velocity_magnitude[alpha >= .95].max(initial=0)),
                             max_speed_bulk_gas=float(velocity_magnitude[alpha <= .05].max(initial=0)),
                             step=step, time_s=step * si['dt_s'],
                             front_cell_H=(int(wet_x[-1])+1)/c['H'] if len(wet_x) else 0.,
                             front_interp_H=front/c['H'], wall_wet=at_wall,
                             com_z_H=float((alpha*z).sum()/alpha.sum()/c['H']),
                             phase_relative_error=float(abs(h.sum()/initial_mass - 1)), max_speed=speed))
        if guard:
            status = 'speed_guard'
            break
        if step < c['steps']:
            f, h = model.step(f, h, 'reference')
    path = output / f'grid_{scale:g}'
    path.mkdir(parents=True, exist_ok=True)
    with (path / 'history.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    summary = dict(scale=scale, shape_zyx=grid, configuration=c, SI=si, status=status,
                   completed_step=step, peak_lattice_speed=peak, final=rows[-1])
    (path/'report.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(scale, status, step, rows[-1], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('scales', type=float, nargs='+')
    args = p.parse_args()
    for scale in args.scales:
        run_grid(scale, args.output)
