import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from interface_source.compare import compare, ValidationError
from milestone36 import run as runner

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'milestone36/results/gate_1'
PREFIX = ROOT/'interface_source/results/gate_1_prefix_64'


@pytest.fixture
def candidate(tmp_path):
    for name in ('report.json', 'history.csv', 'fields.npz', 'final_populations.npz'):
        shutil.copyfile(PREFIX/name, tmp_path/name)
    return tmp_path


def change_npz(directory, filename, field, change):
    file = directory/filename
    with np.load(file) as saved:
        contents = {key: saved[key] for key in saved}
    contents[field] = change(contents[field])
    np.savez_compressed(file, **contents)


def test_historical_prefix(candidate):
    result = compare(candidate, BASE)
    assert result['completed_steps'] == result['endpoint_baseline_step'] == 64
    assert set(result['population_max_abs']) == {'f', 'h'}


@pytest.mark.parametrize('filename,field,where', [('fields.npz','pressure','NaN'),
    ('fields.npz','wall_alpha','NaN'),('final_populations.npz','h','NaN'),
    ('fields.npz','velocity','shape'),('fields.npz','steps','schedule'),('final_populations.npz','f','delta')])
def test_corruption(candidate, filename, field, where):
    def change(array):
        if where == 'shape':
            return array[:,:1]
        if where == 'schedule':
            array[0] = 1
        elif where == 'NaN':
            array.flat[-1] = np.nan
        else:
            array.flat[-1] += 1
        return array
    change_npz(candidate,filename,field,change)
    with pytest.raises(ValidationError):
        compare(candidate,BASE)


@pytest.mark.parametrize('kind', ['gravity','SI','partial','summary'])
def test_metadata(candidate, kind):
    p = candidate/'report.json'
    r = json.loads(p.read_text())
    if kind == 'gravity':
        r['configuration']['gravity'] *= 2
    elif kind == 'SI':
        r['SI']['dt_s'] *= 2
    elif kind == 'partial':
        r['status'] = 'completed'
    else:
        r['max_phase_relative_error'] = 0
    p.write_text(json.dumps(r))
    with pytest.raises(ValidationError):
        compare(candidate,BASE)


def test_missing_populations(candidate):
    (candidate/'final_populations.npz').unlink()
    with pytest.raises(FileNotFoundError):
        compare(candidate,BASE)


def test_optimized_python_rejects_pressure_error(candidate):
    def perturb(a):
        a[-1,0,0,0]+=1
        return a
    change_npz(candidate,'fields.npz','pressure',perturb)
    p = subprocess.run([sys.executable,'-O','-m','interface_source.compare',str(candidate),str(BASE)],
                       capture_output=True,text=True)
    assert p.returncode != 0 and 'pressure difference' in p.stderr


def test_first_step_failure_invalidates_prior_success(tmp_path):
    class Broken(runner.PolynomialDamBreak):
        def step(self, *args, **kwargs):
            raise RuntimeError('first-step test')
    out = tmp_path/'gate_1_prefix_1'
    out.mkdir()
    previous = '{"status":"completed","previous":true}'
    (out/'report.json').write_text(previous)
    (out/'fields.npz').write_bytes(b'previous output')
    with pytest.raises(RuntimeError,match='first-step test'):
        runner.run('gate',max_steps=1,solver_type=Broken,output_root=tmp_path)
    record = json.loads((out/'report.json').read_text())
    assert (record['status'],record['steps'],record['attempted_step']) == ('failed',0,1)
    assert record['error'] == 'first-step test' and not (out/'fields.npz').exists()
    previous_dir, = (out/'previous_runs').iterdir()
    assert (previous_dir/'report.json').read_text() == previous
    assert (previous_dir/'fields.npz').read_bytes() == b'previous output'
    with pytest.raises(ValidationError,match='failed'):
        compare(out,BASE)
    result = runner.run('gate',max_steps=1,output_root=tmp_path)
    assert result['status'] == 'prefix_completed' and result['run_id'] != record['run_id']
    assert (out/'vtk/step_0001.vti').is_file()


def test_export_failure(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError('injected export failure')
    monkeypatch.setattr(runner,'write_series',fail)
    with pytest.raises(OSError,match='injected export failure'):
        runner.run('gate',refine=.5,max_steps=1,output_root=tmp_path)
    out = tmp_path/'gate_0.5_prefix_1'
    assert json.loads((out/'report.json').read_text())['status'] == 'failed'
    assert not (out/'fields.npz').exists()


def test_concurrent_writer_preserves_current_run(tmp_path):
    out = tmp_path/'reference_1_prefix_1'
    out.mkdir()
    (out/'report.json').write_text('{"status":"running","run_id":"holder"}')
    with (out/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with pytest.raises(RuntimeError,match='another run'):
            runner.run('reference',max_steps=1,output_root=tmp_path)
    assert json.loads((out/'report.json').read_text())['run_id'] == 'holder'
