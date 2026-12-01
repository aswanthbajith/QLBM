"""Offline collision circuit export, optional Qiskit transpilation / IBM submission.
No physical job is submitted without --submit and an explicit backend.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import experiment as e
import collision_increment as c
from qpu import build,metrics

def uniform_spec(ratio=10.,coupled=True,steps=0):
    # Equal spatial profile allows us to remove both position controls on every
    # collision rotation; position preparation is just two Ry(pi/2).
    f=np.broadcast_to(c.example(17,ratio)[:1],(4,3,2)).copy();t=c.bgk1(f,(.45,.85),coupled)
    a=np.zeros(8);b=np.zeros(8)
    for v,p in np.ndindex((3,2)): a[2*v+p]=f[0,v,p];b[2*v+p]=t[0,v,p]
    prep=e.prep(e.encode(a,True))+[e.gate(3,angle=np.pi/2),e.gate(4,angle=np.pi/2)]
    raw=c.dilation(a,b,3,(1,2),[[2*v+p for v in range(3)] for p in (0,1)])
    def move(q):return q if q<3 else q+2
    col=[e.gate(move(g[0]),tuple(move(q) for q in g[1]),g[2],g[3]) for g in raw]
    gs=prep+col+e.periodic()*steps; masses=f.sum(axis=(0,1)); ref=c.flat1(t)
    for _ in range(steps):ref=e.reference1(ref)
    return gs,masses,e.encode(ref,True),len(prep),len(col)

def specs():
    items=[]
    for ratio,coupled,steps in [(1.,False,0),(10.,True,0),(10.,True,1),(1000/1.2,True,0)]:
        gs,m,p,np_,nc=uniform_spec(ratio,coupled,steps);items.append((f'uniform_ratio_{ratio:.3g}_coupled_{coupled}_stream_{steps}',gs,m,p,np_,nc))
    f=c.example(17,10.);t=c.bgk1(f);pre,col,stream,m=c.circuit(c.flat1(f),c.flat1(t),5,(1,2),c.groups1(),e.periodic())
    items.append(('nonuniform_collision_stream',pre+col+stream,m,e.encode(e.reference1(c.flat1(t)),True),len(pre),len(col)))
    result=[]
    for name,gs,m,p,np_,nc in items:
        full=abs(e.init_state(7,gs))**2;actual=full.reshape(4,32).sum(0);np.testing.assert_allclose(actual,p,atol=1e-13)
        result.append({'name':name,'gates':gs,'qubits':7,'system_qubits':5,'phase_masses':m.tolist(),'ideal_marginal':p.tolist(),'ideal_joint':full.tolist(),'prep_gates':np_,'collision_gates':nc,'logical_gates':len(gs),'max_controls':max(len(g[1]) for g in gs)})
    return result

def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n;mid=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,mid-half),min(1.,mid+half)]

def collect(job,meta,out):
    reports=[];result=job.result()
    for spec,pub in zip(meta['circuits'],result,strict=True):
        raw=pub.data.c.get_counts();counts=np.zeros(32,dtype=int)
        for k,v in raw.items():counts[int(k.replace(' ',''),2)&31]+=v
        shots=int(counts.sum());p=counts/shots;valid=np.array([((i>>1)&3)!=3 for i in range(32)]); mass=np.array(spec['phase_masses']);target=np.array(spec['ideal_marginal']); reconstructed=e.decode(p*valid,mass,True)
        phasecounts=[int(counts[(np.arange(32)%2==j)&valid].sum()) for j in (0,1)]
        reports.append({'name':spec['name'],'raw_joint_counts':raw,'marginal_counts':counts.tolist(),'shots':shots,'tvd':float(abs(p-target).sum()/2),'invalid_probability':float(p[~valid].sum()),'valid_phase_masses':[float(reconstructed[j::2].sum()) for j in (0,1)],'phase_mass_95pct_intervals':[(2*mass[j]*np.array(wilson(phasecounts[j],shots))).tolist() for j in (0,1)]})
    (out/'hardware_results.json').write_text(json.dumps({'job_id':job.job_id(),'backend':meta['backend'],'results':reports},indent=2))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=c.ROOT/'increment_results'/'qpu_collision');ap.add_argument('--backend');ap.add_argument('--submit',action='store_true');ap.add_argument('--shots',type=int,default=8192);ap.add_argument('--offline-transpile',action='store_true');ap.add_argument('--retrieve',type=Path);args=ap.parse_args()
    if args.submit and (not args.backend or args.offline_transpile or args.retrieve):ap.error('--submit requires an explicit physical --backend only')
    if args.shots<=0:ap.error('shots must be positive')
    if args.retrieve:
        from qiskit_ibm_runtime import QiskitRuntimeService
        meta=json.loads(args.retrieve.read_text());collect(QiskitRuntimeService().job(meta['job_id']),meta,args.retrieve.parent);return
    args.out.mkdir(parents=True,exist_ok=True);data=specs();meta={'backend':None,'job_id':None,'execution':'offline logical gate verification only','circuits':data,'shots_requested':args.shots}
    (args.out/'logical_circuits.json').write_text(json.dumps(meta,indent=2))
    if not (args.backend or args.offline_transpile):print('Exported locally verified logical circuits. No QPU submission.');return
    from qiskit import qpy,transpile
    from qiskit.quantum_info import Statevector
    circuits=[build(s['qubits'],s['gates']) for s in data]
    for s,q in zip(data,circuits):np.testing.assert_allclose(Statevector.from_instruction(q.remove_final_measurements(inplace=False)).probabilities(),s['ideal_joint'],atol=1e-10)
    backend=None
    if args.backend:
        from qiskit_ibm_runtime import QiskitRuntimeService,SamplerV2
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        backend=QiskitRuntimeService().backend(args.backend)
        if backend.configuration().simulator:raise ValueError('Physical backend required')
        isa=generate_preset_pass_manager(backend=backend,optimization_level=2,seed_transpiler=17).run(circuits)
        meta['backend']=backend.name;meta['execution']='physical-backend transpilation only'
    else:
        isa=transpile(circuits,basis_gates=['rz','sx','x','cx'],optimization_level=2,seed_transpiler=17);meta['execution']='generic basis transpilation; no hardware'
    for s,q,t in zip(data,circuits,isa):s['logical_metrics']=metrics(q);s['transpiled_metrics']=metrics(t);s['layout']=str(t.layout)
    out=args.out/str(time.time_ns());out.mkdir();(out/'submission.json').write_text(json.dumps(meta,indent=2))
    with (out/'transpiled.qpy').open('wb') as fp:qpy.dump(isa,fp)
    if args.submit:
        job=SamplerV2(mode=backend).run(isa,shots=args.shots);meta['job_id']=job.job_id();meta['execution']='submitted; results not yet retrieved';(out/'submission.json').write_text(json.dumps(meta,indent=2));print('Submitted',meta['job_id'])
    print(out/'submission.json')
if __name__=='__main__':main()
