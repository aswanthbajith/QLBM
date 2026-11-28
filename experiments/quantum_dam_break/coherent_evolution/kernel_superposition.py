"""Conventional dense simulation of the actual face-product and halfway-flag gate family."""

import argparse
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qulacs import QuantumState
from qulacs.gate import CNOT,TOFFOLI,X
from qlbm import CircuitCompiler
from qlbm.multiphase.gates import product
from qlbm.multiphase.kernels.basis import append_gates
from milestone38.dam_break import write_status


def verify():
    c=product(2,1,True)
    q=QuantumCircuit(c.nqubits)
    q.h([0,1,2,3]);q.s(1);q.cz(0,2)
    append_gates(q,c.gates)
    q.save_statevector("output")
    append_gates(q,c.gates[::-1])
    q.save_statevector("inverse")
    data=CircuitCompiler("QISKIT","QISKIT").compile(q,AerSimulator(),optimization_level=0)
    job=AerSimulator(method="statevector").run(data,shots=1).result()
    if not job.success: raise RuntimeError(job.status)
    native=job.data()
    initial=np.zeros(1<<c.nqubits,complex);expected=initial.copy()
    ties=0
    for a in range(-2,2):
        for b in range(-2,2):
            address=(a%4)|((b%4)<<2)
            amplitude=(1j if address&2 else 1)*(-1 if address&1 and address&4 else 1)/4
            initial[address]=amplitude
            rounded=(a*b+1)//2
            tie=(a*b)%2
            expected[address|((rounded%4)<<4)|(tie<<6)]=amplitude
            ties+=tie
    state=QuantumState(c.nqubits);state.load(initial)
    errors={}
    for name,gate_rows,want in (("output",c.gates,expected),("inverse",c.gates[::-1],initial)):
        for target,a,b in gate_rows:
            gate=X(int(target)) if a<0 else (CNOT(int(a),int(target)) if b<0 else TOFFOLI(int(a),int(b),int(target)))
            gate.update_quantum_state(state)
        errs=[float(np.linalg.norm(np.asarray(native[name])-want)),float(np.linalg.norm(state.get_vector()-want))]
        if max(errs)>5e-13: raise AssertionError((name,errs))
        errors[name]=dict(qiskit_aer_L2=errs[0],qulacs_L2=errs[1])
    return dict(status="completed",qubits=c.nqubits,one_product_gate_count=len(c.gates),coherent_basis_components=16,
                midway_branches=ties,all_amplitudes_compared=1<<c.nqubits,errors=errors,
                compiled_counts=dict(data.count_ops()),simulators=["Qiskit Aer dense statevector","Qulacs dense statevector"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);a=p.parse_args()
    write_status(a.report,dict(status="running"))
    try: out=verify()
    except BaseException as e:
        write_status(a.report,dict(status="failed",error=str(e)));raise
    write_status(a.report,out)
