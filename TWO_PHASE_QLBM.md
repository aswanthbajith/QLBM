# Running the two-phase QLBM

The new opt-in phase-current coupling and compact arithmetic are documented in the [phase flux and momentum research guide](experiments/quantum_dam_break/phase_flux_momentum/README.md).

Both hydrodynamic and phase populations are represented by signed fixed-point registers. The installed module `qlbm.multiphase` composes the coupled timestep, closed-wall transport, recomputation schedule and endpoint observables. Python is used to compile and simulate gates and to check independent references.

## Install and run

Start in the extracted `qlbm-main` directory with Python 3.12. The archive includes a wheel of the modified framework. An editable installation of the source is also supported.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[cpu,multiphase]' pytest
```

This example evolves a curved phase field with a small downstream velocity on a closed three-dimensional lattice. The result is in cell-volume units after dividing by the fixed-point scale. The regional readout only decodes the selected sum after the circuit reverses the fluid evolution.

```python
import numpy as np
from qlbm.multiphase import Physics, evolve

shape = (4, 4, 4)
z, y, x = np.indices(shape)
radius = np.sqrt((x - 1.6)**2 + (y - 1.3)**2 + (z - 1.8)**2)
alpha = 0.5 - 0.42 * np.tanh(radius - 1.5)
populations = np.zeros((26, *shape))
phase_weights = np.array([1/4] + [1/8] * 6)
populations[19:] = phase_weights[:, None, None, None] * alpha
# The opposite x directions inject equal and opposite pressure populations.
populations[1] += 0.002
populations[2] -= 0.002

options = dict(config=Physics(gravity=0), k=48, storage="budgeted",
               share_faces=True, recycle_workspace=True)
final_populations = evolve(populations, 16, **options)
downstream = np.flatnonzero(x.ravel() >= 2)
volume_ticks = evolve(populations, 16, **options, region_sites=downstream)
print(volume_ticks / 2**48)
```

Use `storage="history"` for fewer gates and more population wires. With `"budgeted"`, `banks=None` requests the smallest budget supported by the split schedule. A larger explicit budget can reduce recomputations. The old M38 defaults remain available for exact comparisons. `share_faces=True` preserves the old rounding convention on halfway products. `recycle_workspace=True` clears short-lived routed words during the timestep and reuses their physical wires.

A QCFD-Lab/Qiskit hierarchy for a small instance can be built with `PopulationEvolution(build((2,2,2), k=32, share_faces=True, recycle_workspace=True), 2)`. These circuits use hundreds of thousands of wires even on eight cells. The archive includes a compressed timestep instruction template and a scalar gate walker to verify larger compositions.

## Experiments and history

```bash
cd experiments/quantum_dam_break
export PYTHONPATH="$PWD:../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q milestone38/tests coherent_evolution/tests
python -m coherent_evolution.verify ladder /tmp/qlbm-ladder.json
python -m coherent_evolution.recycling /tmp/qlbm-recycling.json
python -m coherent_evolution.long_run /tmp/qlbm-long.json --recycle-workspace --resume-dir /tmp/qlbm-small-checkpoints
python -m milestone38.dam_break --shape 16 16 32 --steps 1280 --bits 48 --share-faces --recycle-workspace --output /tmp/qlbm-production
python -m coherent_evolution.compare_release /tmp/qlbm-production milestone38/results/dam_break_1280 milestone30/results/reference_1 milestone37/results/gate_1 /tmp/qlbm-compare.json
```

The production command starts in a fresh output directory. To continue after an interruption use the same parameters and directory and add `--resume`. The long small-lattice experiment verifies every resumed register payload with its digest. The host's disk file records the state of a classical gate simulation.

| Question | Start here |
|---|---|
| Which wires, equations, operators and folders make up the algorithm? | [Architecture and equations](experiments/quantum_dam_break/coherent_evolution/ARCHITECTURE.md) |
| What was independently verified and which physical criteria remain open? | [Research findings and progress matrix](experiments/quantum_dam_break/coherent_evolution/REPORT.md) |
| Which published algorithms were considered? | [Source audit](experiments/quantum_dam_break/coherent_evolution/SOURCE_AUDIT.md) |
| What came from previous milestones? | [M38 source map and reproduction guide](QUICKSTART_M38.md) and the Git bundle at the top of the release. |
| Where are the exact gate counts and numerical checks? | [Machine-readable results](experiments/quantum_dam_break/coherent_evolution/results/) |

The source archive is on the local branch `research/coherent-two-phase-evolution`. From the directory containing the bundle, run

```bash
git clone -b research/coherent-two-phase-evolution QLBM-Coherent-Evolution.git.bundle qlbm-history
git -C qlbm-history log --graph --oneline --decorate --all
git -C qlbm-history diff snapshot-m38..HEAD -- qlbm/multiphase
```

The recovered M28–M37 tags are source snapshots. Their IDs can differ from the original historical commit IDs. The release includes the original-to-recovered mapping and the M38 parent commit. The upstream QCFD-Lab repository has its own history. This research branch is distributed in the bundle.

For the signed phase transport during the last timestep, pass `flux_plane=("x", 1)` to `evolve` in place of `region_sites`. Divide the returned integer by `2**k`. A positive value means transfer from x=1 to x=2. The physical flux and the regional mass can each be extracted while uncomputing the endpoint registers.

### Lower-cost endpoint measurements

For `storage="budgeted"`, the regional mass and plane-flux paths use a visiting checkpoint schedule. They retain useful intermediate banks until the observable has been accumulated and then reverse the entire visit. The complete input is restored. The Qiskit component uses the same schedule when an observable is supplied. The full-population result has its own clean-endpoint bank requirement. [Equations, resources and verification](experiments/quantum_dam_break/phase_flux_momentum/README.md)
