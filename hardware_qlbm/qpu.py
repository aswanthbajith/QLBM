"""IBM QPU runner. Requires installed Qiskit and user's saved IBM credentials.
No submission unless --submit is provided. No credentials in project files.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import experiment as e

def append_gates(qc,gs):
    from qiskit.circuit.library import XGate, RYGate
    for g in gs:
        if g[0]=='reset': qc.reset(g[1]); continue
        t,cs,vs,theta=g; base=XGate() if theta is None else RYGate(theta)
        if cs: qc.append(base.control(len(cs),ctrl_state=sum(v<<j for j,v in enumerate(vs)),annotated=True),[*cs,t])
        else: qc.append(base,[t])
    return qc

def build(n,gs):
    from qiskit import QuantumCircuit
    qc=QuantumCircuit(n,n)
    append_gates(qc,gs)
    qc.measure(range(n),range(n)); return qc

def experiments(suite):
    specs=[]
    if suite in ('transport','all'):
        for t in range(4):
            gs=e.prep1()+e.periodic()*t; s=e.init_state(5,gs)
            specs.append((f'transport_{t}',5,gs,s**2,[1.,1.]))
    if suite in ('diffusion','all'):
        for t in (0,1,2,3,6):
            gs=e.prep1()+(e.collision_gates()+e.periodic())*t; s=e.init_state(5,e.prep1()); r=e.density_evolve(np.outer(s,s),(e.collision_gates()+e.periodic())*t)
            specs.append((f'diffusion_{t}',5,gs,np.diag(r).copy(),[1.,1.]))
    if suite=='dam-step':
        f=e.initial2();m=f.sum(axis=(0,1,2,3)); gs=e.prep(e.encode(e.flatten(e.collide2(f)),True))+e.stream2_gates();s=e.init_state(9,gs)
        specs.append(('dam_first_stream',9,gs,s**2,m.tolist()))
    return specs

def metrics(qc):
    ops=[i for i in qc.data if i.operation.name!='barrier']; active={q for i in ops for q in i.qubits}
    return {'circuit_width':qc.num_qubits,'active_qubits':len(active),'depth':qc.depth(),'two_qubit_gates':sum(len(i.qubits)==2 for i in ops),'operations':dict(qc.count_ops())}

def collect(job,meta,out):
    result=job.result(); reports=[]
    for item,sample in zip(meta['circuits'],result,strict=True):
        counts=sample.data.c.get_counts(); shots=sum(counts.values()); p=np.zeros(1<<item['n'])
        for k,v in counts.items():p[int(k.replace(' ',''),2)]=v/shots
        ref=np.array(item['ideal_probability']); valid=np.array([((i>>1)&3)!=3 and (item['n']==5 or ((i>>3)&3)!=3) for i in range(len(p))]); valid_mass=e.decode(p*valid,item['physical_phase_masses'],True)
        reports.append({'name':item['name'],'counts':counts,'shots':shots,'total_variation_distance':float(abs(p-ref).sum()/2),'invalid_probability':float(p[~valid].sum()),'reconstructed_valid_phase_mass':[float(valid_mass[j::2].sum()) for j in (0,1)]})
    (out/'hardware_results.json').write_text(json.dumps({'job_id':job.job_id(),'backend':meta['backend'],'results':reports},indent=2)); print(json.dumps(reports,indent=2))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--backend');ap.add_argument('--suite',choices=['transport','diffusion','all','dam-step'],default='transport');ap.add_argument('--shots',type=int,default=8192);ap.add_argument('--submit',action='store_true');ap.add_argument('--retrieve',type=Path,help='submission.json from an earlier job');ap.add_argument('--out',type=Path,default=Path('qpu_runs'));args=ap.parse_args()
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    from qiskit import qpy
    service=QiskitRuntimeService()
    if args.retrieve:
        meta=json.loads(args.retrieve.read_text()); collect(service.job(meta['job_id']),meta,args.retrieve.parent);return
    if not args.backend:ap.error('--backend required; select a real backend available in your account')
    backend=service.backend(args.backend)
    if backend.configuration().simulator:raise ValueError('Physical backend required')
    specs=experiments(args.suite); circuits=[build(n,g) for _,n,g,_,_ in specs]
    pm=generate_preset_pass_manager(backend=backend,optimization_level=2,seed_transpiler=17); isa=pm.run(circuits)
    out=args.out/f'{args.suite}_{time.time_ns()}';out.mkdir(parents=True)
    meta={'backend':backend.name,'shots_requested':args.shots,'suite':args.suite,'job_id':None,'circuits':[{'name':name,'n':n,'ideal_probability':p.tolist(),'physical_phase_masses':m,'logical':metrics(qc),'transpiled':metrics(tqc)} for (name,n,g,p,m),qc,tqc in zip(specs,circuits,isa)]}
    (out/'submission.json').write_text(json.dumps(meta,indent=2));
    with (out/'transpiled.qpy').open('wb') as fp:qpy.dump(isa,fp)
    print('Transpilation record:',out/'submission.json')
    if not args.submit:return
    job=SamplerV2(mode=backend).run(isa,shots=args.shots);meta['job_id']=job.job_id();(out/'submission.json').write_text(json.dumps(meta,indent=2));print('Submitted physical job:',job.job_id(),flush=True)
    # Return immediately; retrieve explicitly with --retrieve to avoid waiting on the QPU queue.
if __name__=='__main__':main()
