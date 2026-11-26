"""Validate a complete run or prefix against an aligned, independently saved baseline."""
import argparse
import json
from pathlib import Path

import numpy as np


class ValidationError(ValueError):
    """A saved result violates the comparison contract."""


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def finite(array, shape, label):
    require(array.shape == shape, f'{label}: expected shape {shape}, got {array.shape}')
    require(np.issubdtype(array.dtype, np.number) and np.isfinite(array).all(), f'{label}: non-finite or nonnumeric data')


def read_run(directory):
    raw = (directory/'report.json').read_bytes()
    r = json.loads(raw)
    require(r.get('status') in ('completed', 'prefix_completed'), f'{directory}: {r.get("status")}')
    count, horizon = r['steps'], r['configuration']['steps']
    require(isinstance(count, int) and 0 < count <= horizon, 'invalid completed step')
    require(r['status'] == ('completed' if count == horizon else 'prefix_completed'), 'inconsistent completion status')
    require(r.get('requested_steps', count) == count and r['initial']['step'] == 0 and r['final']['step'] == count,
            'inconsistent report endpoints')
    require(r['mode'] in ('gate', 'reference'), 'unknown backend')
    return r, raw


def read_history(directory, count):
    h = np.genfromtxt(directory/'history.csv', delimiter=',', names=True, ndmin=1)
    require(np.array_equal(h['step'], np.arange(count+1)), f'incomplete history in {directory}')
    for name in h.dtype.names:
        finite(h[name], (count+1,), 'history '+name)
    return h


def saved_steps(report):
    end = report['steps']
    stride = max(1, int(64 * report['configuration']['refine']))
    return np.unique(np.append(np.arange(0, end+1, stride, dtype=int), end))


def field_shape(name, grid, count, frames):
    if name in ('wall_alpha', 'wall_pressure'):
        return (count+1, *grid[:2])
    return (frames, 3, *grid) if name == 'velocity' else (frames, *grid)


FIELDS = ('alpha', 'phi', 'rho', 'mu', 'pressure', 'velocity', 'speed', 'jz', 'dynamic_pressure',
          'wall_pressure', 'wall_alpha')


def compare_fields(candidate, baseline, r, old, grid, allow_extra_endpoint=False):
    steps = saved_steps(r)
    previous = saved_steps(old)
    common, ci, bi = np.intersect1d(steps, previous, return_indices=True)
    require(np.array_equal(common, steps) or (allow_extra_endpoint and np.array_equal(common, steps[:-1])),
            'unaligned snapshots')
    differences = {}
    with np.load(candidate/'fields.npz') as source, np.load(baseline/'fields.npz') as target:
        for file, expected in ((source, steps), (target, previous)):
            ts = file['steps']
            require(np.issubdtype(ts.dtype, np.integer) and np.array_equal(ts, expected), 'invalid snapshot schedule')
        for name in FIELDS:
            a, b = source[name], target[name]
            finite(a, field_shape(name, grid, r['steps'], len(steps)), name)
            finite(b, field_shape(name, grid, old['steps'], len(previous)), name)
            if name.startswith('wall_'):
                b = b[:r['steps']+1]
            else:
                a, b = a[ci], b[bi]
            delta = a-b
            differences[name] = float(np.abs(delta).max())
            limit = 1e-8 if old['mode'] == 'gate' else 1e-7
            if name in ('pressure', 'wall_pressure'):
                limit = min(limit, 1e-9)
            require(differences[name] < limit, f'{name} difference {differences[name]} exceeds {limit}')
            if name in ('alpha', 'wall_alpha'):
                require(np.array_equal(a >= .5, b >= .5), f'{name} liquid mask differs')
    return differences


def compare(candidate, baseline, endpoint_baseline=None):
    candidate, baseline = Path(candidate), Path(baseline)
    r, original = read_run(candidate)
    old, old_original = read_run(baseline)
    end = r['steps']
    require(end <= old['steps'], 'baseline is shorter than candidate')
    require(r['configuration'] == old['configuration'] and r['SI'] == old['SI'], 'configuration or SI mismatch')
    grid = tuple(r['configuration']['shape'])
    require(len(grid) == 3 and min(grid) > 0, 'invalid spatial grid')
    hist, ref = read_history(candidate, end), read_history(baseline, old['steps'])
    require(hist.dtype.names == ref.dtype.names, 'history columns differ')
    for name in ('front', 'floor_width', 'left_height'):
        require(np.array_equal(hist[name], ref[name][:end+1]), f'{name} history differs')
    phase_error = float(np.max(np.abs(hist['phase_relative_error'])))
    require(phase_error < 1e-10 and phase_error == r['max_phase_relative_error'], 'phase conservation mismatch')
    require(float(np.max(np.abs(hist['material_relative_error']))) < 1e-9, 'material conservation mismatch')
    require(hist['min_alpha'].min() >= -1e-10 and hist['max_alpha'].max() <= 1+1e-10, 'phase bounds exceeded')

    endpoint = baseline
    if end < old['steps']:
        stem = baseline.name.split('_prefix_')[0]
        endpoint = Path(endpoint_baseline) if endpoint_baseline else baseline.with_name(f'{stem}_prefix_{end}')
        require(endpoint.resolve() != candidate.resolve() and (endpoint/'report.json').is_file(),
                f'matching baseline populations required at step {end}; supply a saved prefix with --endpoint-baseline')
    elif endpoint_baseline is not None:
        require(Path(endpoint_baseline).resolve() == baseline.resolve(), 'redundant endpoint points to a different baseline')
    peer, peer_original = read_run(endpoint)
    require(peer['steps'] == end and peer['mode'] == old['mode'] and peer['configuration'] == old['configuration']
            and peer['SI'] == old['SI'], 'endpoint experiment mismatch')
    differences = compare_fields(candidate, baseline, r, old, grid, allow_extra_endpoint=endpoint != baseline)
    if endpoint != baseline:
        endpoint_diffs = compare_fields(candidate, endpoint, r, peer, grid)
        differences = {key: max(value, endpoint_diffs[key]) for key, value in differences.items()}
    pop_diffs = {}
    with np.load(candidate/'final_populations.npz') as a, np.load(endpoint/'final_populations.npz') as b:
        for key, directions in (('f', 19), ('h', 7)):
            x, y = a[key], b[key]
            finite(x, (directions, *grid), key)
            finite(y, (directions, *grid), key)
            pop_diffs[key] = float(np.max(abs(x-y)))
            require(pop_diffs[key] < (1e-8 if old['mode'] == 'gate' else 1e-7), f'{key} terminal populations differ')
    for path, raw in ((candidate, original), (baseline, old_original), (endpoint, peer_original)):
        require((path/'report.json').read_bytes() == raw, f'run changed during validation: {path}')
    return dict(completed_steps=end, full_horizon=r['configuration']['steps'], snapshot_steps=saved_steps(r).tolist(),
                max_abs_difference=differences, population_max_abs=pop_diffs, endpoint_baseline_step=end,
                max_phase_relative_error=phase_error, all_geometry_histories_agree=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('--endpoint-baseline', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.candidate, args.baseline, args.endpoint_baseline), indent=2, allow_nan=False))
