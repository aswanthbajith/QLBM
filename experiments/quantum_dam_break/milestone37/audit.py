"""Gate/reference verification and end-to-end I/O accounting on saved M36 fields."""
import argparse
import json
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from milestone18.transport import C19
from milestone21.solver import derivatives
from milestone34.resource_depth import depth
from milestone34.sparse_audit import apply, encode
from milestone37.circuit import circuit


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def edge_inputs(c):
    """Construct axis-aligned and mixed gradients immediately around the cutoff."""
    axis = [int(np.flatnonzero(np.all(C19 == v, axis=1))[0]) for v in np.eye(3, dtype=int)]
    centre = isqrt(c.cut)//2
    cases = [(x,y,z) for x in range(-3,4) for y in range(-3,4) for z in range(-3,4)]
    for i in range(3):
        for sign in (-1, 1):
            for near in range(max(0,centre-4),centre+6):
                g = [0,0,0]
                g[i] = sign*near
                cases.append(tuple(g))
    v = np.full((len(cases),19),c.S//2,dtype=np.int64)
    v[:,axis] += np.array(cases)
    rng = np.random.default_rng(37)
    return np.vstack([v, rng.integers(0, c.S+1, (1000,19)), np.zeros((1,19), dtype=np.int64),
                      np.full((1,19), c.S, dtype=np.int64)])


def sparse_check(c, v):
    """Separate integer-basis simulator acting on four distinct complex amplitudes."""
    states = v[[0, len(v)//2, -2, -1]]
    coeff = np.array([1, 2j, -.5+1j, -2], complex)
    coeff /= np.linalg.norm(coeff)
    initial = {encode(row, c.input_widths): a for row, a in zip(states, coeff)}
    require(len(initial) == 4, 'duplicate basis branches')
    wanted = {encode(row,c.input_widths) | encode(out,c.output_widths,c.inputs): a
              for row,out,a in zip(states,c.reference(states),coeff)}
    gates = c.gates.tolist()
    actual = {apply(key,gates): a for key,a in initial.items()}
    require(actual == wanted, 'complex-branch mapping failed')
    gates.reverse()
    require({apply(key,gates): a for key,a in actual.items()} == initial,'complex-branch inverse failed')


def conventional_source(a, xi):
    g, _ = derivatives(a)
    length = np.linalg.norm(g,axis=0)
    unit = np.divide(g,length,out=np.zeros_like(g),where=length>1e-10)
    result = np.zeros((7,*a.shape))
    result[1::2] = unit * (a*(1-a)/(2*xi))
    result[2::2] = -result[1::2]
    return result


def main(directory, output):
    output.mkdir(parents=True, exist_ok=True)
    c = circuit(48)
    extra = {}
    for k in (24,32,40,48):
        q = circuit(k)
        tests = edge_inputs(q)
        require(np.array_equal(q.evaluate(tests),q.reference(tests)), f'{k}-bit edge inputs')
        extra[k] = dict(cases=len(tests), guard_bits=q.guard)
    sparse_check(c, edge_inputs(c))
    xi = json.loads((directory/'report.json').read_text())['configuration']['xi']
    rows = []
    samples = []
    with np.load(directory/'fields.npz') as data:
        for step, a in zip(data['steps'],data['alpha']):
            v = c.inputs_from_field(a)
            out = c.evaluate(v,verify=True)
            expected = c.reference(v)
            require(np.array_equal(out,expected),'fixed-point reference mismatch')
            g = c.stencil.reference(v).astype(float)/(12*c.S)
            mag = np.linalg.norm(g, axis=1)
            active = mag > 1e-10
            require(np.array_equal(out[:,-1].astype(bool),active),'cutoff mismatch')
            normal = np.divide(g, mag[:,None], out=np.zeros_like(g), where=active[:,None])
            norm_error = float(np.abs(out[:,:3]/c.S-normal).max())
            require(norm_error < 2e-14, 'normal precision loss')
            b = a.ravel()*(1-a.ravel())
            src_error = float(np.max(abs(out[:,3:9:2]/(2*xi*c.S)-normal*b[:,None]/(2*xi))))
            require(src_error < 3e-15 and np.array_equal(out[:,4:9:2],-out[:,3:9:2]),'source precision loss')
            hamming = np.bitwise_count(v.view(np.uint64) & np.uint64((1<<(c.k+2))-1)).sum(axis=1)
            rows.append(dict(step=int(step), cells=len(v), active=int(active.sum()),
                             max_normal_error=norm_error,max_source_error=src_error,
                             loading_X=int(hamming.sum()),max_loading_X_per_cell=int(hamming.max())))
            if step in (0,640,1280):
                c.source(a,xi); conventional_source(a,xi)
                for _ in range(5):
                    timing = {}
                    src = c.source(a,xi,timing)
                    require(np.array_equal(src[1:].reshape(6,-1).T*(2*xi*c.S),out[:,3:9])
                            or np.max(abs(src[1:].reshape(6,-1).T-out[:,3:9]/(2*xi*c.S)))==0,
                            'source-only readout mismatch')
                    t = perf_counter()
                    conventional_source(a,xi)
                    timing['vectorized_classical'] = perf_counter()-t
                    samples.append(dict(step=int(step),**timing))
    timing = {name: float(np.median([r[name] for r in samples])) for name in samples[0] if name!='step'}
    resource = c.resources()
    resource.update(logical_depth=depth(c.gates,c.nqubits),input_words=19,
                    measured_source_bits_per_cell=6*(c.k+2), optional_additional_normal_and_flag_bits=3*(c.k+2)+1,
                    ideal_basis_shots_per_cell=1)
    report = dict(fractional_bits=c.k, root_guard_bits=c.guard, threshold_squared_integer=c.cut,
                  snapshots=rows, saved_cells=sum(r['cells'] for r in rows), additional_tests=extra,
                  max_normal_error=max(r['max_normal_error'] for r in rows),max_source_error=max(r['max_source_error'] for r in rows),
                  integer_disagreements=0,cutoff_disagreements=0,inputs_preserved=True,workspace_clean=True,
                  inverse_checked=True,complex_superposition_branches=4, resources=resource,
                  median_seconds=timing,timing_samples=samples)
    (output/'circuit_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'connected_interface_gates.npz',gates=c.gates,
                        input_widths=c.input_widths,output_widths=c.output_widths,k=c.k,guard=c.guard,
                        qubits=c.nqubits)
    print(report['saved_cells'],report['max_normal_error'],report['max_source_error'],resource,timing,flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('output', type=Path)
    args=p.parse_args()
    main(args.directory,args.output)
