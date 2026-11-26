# QLBM Milestone 37

The current addition is in `experiments/quantum_dam_break/milestone37`. It includes a connected quantum gradient, interface-normal and phase-source calculation, validation repairs, the complete 1,280-step output, and grid/stress investigation results.

Use Python 3.12 to create an isolated environment at the project root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/quantum_dam_break/milestone37/requirements.txt
cd experiments/quantum_dam_break
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m interface_source.compare milestone37/results/gate_1 milestone36/results/gate_1
python -m milestone37.run
```

Read `milestone37/README.md` for test commands, circuit equations and measured resources. The latest technical report is `milestone37/QLBM-Milestone37-Report.pdf`. The numerical comparison and physical investigation are included under `milestone37/results`.

This package continues the recovered M36 source tree and includes all available numerical archives, source code and animations. ParaView exports are included for M37 and required historical test fixtures. Earlier ParaView exports can be regenerated from the retained numerical fields. Two missing classical-reference array files were regenerated and matched their original M30 hashes. The 2026-11-26 project audit documents that recovery. M36 provenance records commit 764b9ee2c17c7168d0062d11937796d63ddd9533. M37 provenance and the source patch record the changes in this package.
