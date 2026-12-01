# Local hardware research baseline audit

Audit performed before new edits on 1 December 2026. All project operations were local; no fetch, push, or remote mutation was performed.

> Historical checkpoint: this first section records the earlier `8e9577b` audit. The re-audit below supersedes its repository, backup, environment, and reproduction state for the `0dfa838` checkpoint.

## Repository state

- Command working directory: `/home/aswa/Downloads/QLBM-0.9.2-research` (not a Git checkout).
- Repository root: `/home/aswa/research/QLBM-local`.
- Branch: `research/hardware-efficient-qlbm-recovery`.
- HEAD: `8e9577b509d150da8c8e0179964375e829261c83`.
- Base: `0cfa33699888b53d93e8dca912ec977ac95357b0` (`v0.9.2-research`).
- Recovery snapshot: `134b401014e76ced3740787006b52a782d5ce980`.
- The pre-edit worktree, index, and `hardware_qlbm/` ignored-path listing were clean.
- Remote `origin` is recorded in Git, but this audit made no remote request or write.
- Local and remote-tracking branches and the three research tags were inventoried. The recovered branch is based on `0cfa336`; its two local commits are `134b401` and `8e9577b`.
- `git cat-file -e 5142faa^{commit}` fails, no local branch contains it, and local `research/hardware-efficient-qlbm` is absent. The recovered ZIP has no Git history and does not restore this missing branch.

## Existing backup inspection

The existing files in `/home/aswa/Downloads/QLBM-Recovery-2026-12-01/` were not overwritten. The working-tree ZIP passed `zipfile.testzip()` with 876 entries, including 88 `hardware_qlbm/` paths and no `.git` entries. The existing bundle passed `git bundle verify` and `git bundle list-heads` in this checkout; it contains 16 refs, the recovered branch at `8e9577b`, and tags `v0.9.0-research`, `v0.9.1-research`, and `v0.9.2-research`.

Existing artifact SHA-256 values:

- `QLBM-Hardware-Research-Current.bundle`: `a461bae301b588f375d7c4f053af17018d988564a7087bb29d809d8c85e890dc`
- `QLBM-Hardware-Research-Working-Tree.zip`: `d546a0d064d1b6119cbda8d1b71ada20565817c6694116826fe664ccf456e3e1`
- `manifest-current.json`: `46ee1c8c8bcfb8e29d47d415eb3eef258381f858f0fb68fa466ab1376553b3bd`

No credential file or local account configuration was opened. The account configuration remains outside the repository and is excluded from all exports.

## Environment and test commands

- Python: `/usr/bin/python3`, version `3.14.4`.
- NumPy `2.3.5`, Matplotlib `3.10.7`, Pillow `12.1.1`.
- `pytest`, Qiskit, Qiskit Runtime, SciPy, VTK, and pandas are not installed in this interpreter.
- The repository's `make test` target invokes its CPU virtual environment's pytest executable; that environment does not exist in this checkout. `python3 -m pytest` is unavailable because the pytest module is missing.
- The hardware prototype's reproducible scripts are `streaming_optimization.py`, `collision_increment.py`, `dam_increment.py`, and `export_increment.py`, all under `hardware_qlbm/`.
- The checkout's two primary research status reports are `hardware_qlbm/RESEARCH_STATUS.md` and `hardware_qlbm/STREAMING_OPTIMIZATION.md`.

## Reproduction before new implementation

These commands were run before editing the project files:

```sh
cd /home/aswa/research/QLBM-local/hardware_qlbm
python3 streaming_optimization.py
python3 collision_increment.py
python3 dam_increment.py
```

They reproduced the recorded logical stream counts (42 gates / depth 36 versus 378 / depth 378), all 512 full-link basis checks, zero complex-superposition amplitude error, the 128 D1Q3 collision cases, and the 12-step D2Q9 reduced proxy. The saved metrics matched the existing reports and the repository remained clean after these deterministic reruns.

The D1Q3 collision is a classically state-conditioned BGK target followed by a unitary dilation of a stochastic local direction-redistribution channel. It is not a fixed nonlinear quantum operation. The D2Q9 dam-release proxy computes a classical collision/recoloring target and body-force shift, dilates its local redistribution into gates, then uses exact classical reconstruction and re-preparation between time steps. It has no calibrated capillary stress or validated water/air closure; no 4x4 physical dam-break model is claimed.

## Re-audit and reproduction from `0dfa838`

This re-audit began before implementation changes on 1 December 2026. All source, test, and backup operations remained on the laptop. No fetch, backend query, paid execution, or remote write occurred.

### Verified checkout state

- The shell working directory was `/home/aswa/Downloads/QLBM-0.9.2-research`, which is not a Git checkout. The target Git root is `/home/aswa/research/QLBM-local`.
- The recovery checkout is on `research/hardware-efficient-qlbm-recovery` at `0dfa838854ef8f950f60213dd0e5742909474dd7`. Its recent branch history is `0dfa838` → `0491624` → `8e9577b` → `134b401` → `0cfa336` (`v0.9.2-research`). The shared base is an ancestor of HEAD.
- `0dfa838` and `0cfa336` resolve locally. `5142faa` and local `research/hardware-efficient-qlbm` do not exist. This is the recovered ZIP snapshot and later local work, not the historical branch ending at `5142faa`.
- Before implementation, the recovery worktree was clean: 905 tracked files, zero untracked files, and 13 ignored paths. Ignored path contents were not read. No reset, clean, rebase, or branch change was run.
- The parent `/home/aswa/Research/QLBM` remained clean on `research/phase-flux-momentum` at `0cfa33699888b53d93e8dca912ec977ac95357b0`.
- `origin` is configured in Git. Its URL is `https://github.com/aswanthbajith/QLBM.git`; no remote request or mutation was made. Local refs include only the recovery branch; remote-tracking refs include the parent branch and the recorded project branches. Tags are `v0.9.0-research`, `v0.9.1-research`, and `v0.9.2-research`.

### Existing backups

The newest pre-edit artifacts were inspected without overwriting them:

- `/home/aswa/Downloads/QLBM-Recovery-2026-12-01/QLBM-Hardware-Research-0dfa838.bundle`, SHA-256 `5d8076812155019f88c408e8c1fec79e3434a82a1837ec0818afc4c869c0c99b`.
- `/home/aswa/Downloads/QLBM-Recovery-2026-12-01/QLBM-Hardware-Research-0dfa838-Working-Tree.zip`, SHA-256 `adf21a27b891d3ba1554ef96682ea94b4836076eb2fed1790a05b15b2a85f19f`.
- `/home/aswa/Downloads/QLBM-Recovery-2026-12-01/manifest-0dfa838.json`, SHA-256 `45a09fff4f4ca253446946299510c65489e5099687c9db89b5de3ad918b8fe75`.

The bundle passed `git bundle verify` and `git bundle list-heads`. A fresh clone recovered branch `research/hardware-efficient-qlbm-recovery` at `0dfa838`, the three research tags, and the expected hardware source files. The ZIP passed its CRC check with 904 entries and no `.git` entries; source files were present and no credential-like paths matched the exclusion audit. Older bundles at `134b401` and `8e9577b` are valid but stale. These artifacts predate the change below, so new delivery artifacts are required.

### Environment and baseline reproduction

- Python is `/usr/bin/python3.14`, version `3.14.4`; NumPy is `2.3.5` and Matplotlib is `3.10.7`.
- `pytest`, Qiskit, Qiskit Runtime, SciPy, VTK, and pandas are unavailable in this interpreter. Standard-library `unittest` is available.
- A recognized IBM account-configuration file exists in a standard local location, but it was not opened. With Qiskit and Runtime absent, authorization, backend names, connectivity, calibration, shot limits, and queue status could not be checked. No job was submitted.
- Existing `test_qpu_transport.py` and `test_resource_accounting.py` passed before edits (13 tests). Existing pytest-style assertion functions were run via a small local compatibility harness because pytest is absent (21 function/assertion cases). This is a fallback check, not a pytest run.
- Existing baseline producers were run with output roots redirected to local temporary directories. `qpu_transport.prepare_suite()` reproduced 12 five-qubit cases with maximum TVD `1.04e-16`; `experiment.run(steps=12)` checked all 512 D2Q9 states and had maximum proxy population error `6.66e-16`; `collision_increment.run()` checked 128 D1Q3 cases with maximum population error `5.68e-13` and eight adaptive steps with maximum error `7.99e-15`.
- `streaming_optimization.run()` reproduced 378 → 42 logical gates and 378 → 36 ASAP depth for the legacy and factored full-link circuits. `dam_increment.run()` reproduced 12 steps / 13 snapshots, maximum reference error `7.77e-16`, phase-mass error `7.11e-15`, momentum-balance residual `2.62e-15`, and a 17-qubit whole-step width. No checked-in result was overwritten.

### Validated local implementation after the audit

Commit `b34da0b` adds raw-count analysis to the five-qubit transport pipeline. It now reports squared Bhattacharyya fidelity, phase-mass error, per-phase and total momentum errors, and pointwise momentum intervals based on empirical multinomial variance. Invalid outcomes remain in the full-shot denominator; decoding still uses the externally supplied phase-mass scales without postselection renormalization. The intervals are diagnostics, not hardware noise results.

After the implementation, `python3 -m unittest -v test_qpu_transport test_resource_accounting` passed 14 tests; `python3 -m py_compile qpu_transport.py test_qpu_transport.py` passed; `git diff --check` passed; and the pytest-unavailable fallback harness passed 21 assertion cases. Synthetic count tests establish analysis behavior only. They are not physical measurements.

## Continuation from `e6ea34a` — SDK compilation and collision validation

This continuation started in `/home/aswa/Downloads/QLBM-0.9.2-research`, which is not the Git root. The recovery checkout is `/home/aswa/research/QLBM-local` on `research/hardware-efficient-qlbm-recovery`, initially at `e6ea34a4639a41e4308ef56db613b22ab15c48b8`; its preceding commits include `b34da0b`, `0dfa838`, and `0cfa336`. The separate parent checkout `/home/aswa/Research/QLBM` remained clean at `0cfa336` on `research/phase-flux-momentum`. The recovery checkout was clean before this continuation's edits. No reset, clean, rebase, remote write, or physical job was run.

The original checkout, parent checkout, and local bundle candidates were checked for the reported history. Commit `5142faa` and branch `research/hardware-efficient-qlbm` are absent from both checkouts. Local bundles under the requested `Research`, `research`, `Downloads`, and `Documents/antigravity` search roots were inspected. The available hardware recovery bundles end at `134b401`, `0dfa838`, `8e9577b`, or `e6ea34a`; the incremental `QLBM-v0.9.0-research.bundle` was applied to its local milestone-28 base and also did not contain `5142faa`. Thus the latest reported five-commit hardware branch remains unrecovered; the ZIP recovery is not that branch.

### Optional Qiskit SDK and compilation

No system Python or project dependency was changed. CPython 3.13.18 was installed with `uv` into the user's local toolchain, and Qiskit 2.6.2 plus IBM Runtime 0.52.1 were installed into `/home/aswa/.venvs/qlbm-quantum-20261201`. Exact commands and package versions are in [`QPU_SDK_SETUP.md`](QPU_SDK_SETUP.md); optional pins are in `qpu-requirements.txt`.

`qpu_compile.py` compiled the 12 five-qubit transport circuits to generic `rz/sx/x/cx` with optimization level 2 and seed 17. Existing preparation results were 1,323–1,390 gates, depth 961–1,019, and 402–438 generic CX; exact known-state `StatePreparation` results were 120–207 gates, depth 107–165, and 26–62 generic CX. The average generic CX reduction was 89.52%. Ideal Statevector checks passed. There was no backend Target, coupling map, physical mapping, or routing, so these are not native-hardware costs. The latest saved QPY and JSON output is `increment_results/native_compile/stateprep-comparison-qiskit-2.6.2-runtime-0.52.1-20261201-final/`.

The Runtime service check raised `AccountNotFoundError` because no usable default account was available. No backend list request followed, no backend properties were queried, and no job was submitted. Account configuration contents were not opened, printed, copied, or committed. Target-aware compilation and physical QPU results remain blocked by external authorization.

### D1Q3 collision validation

`collision_validation.py` generated 416 cases from four density ratios, four relaxation pairs, coupled/uncoupled modes, five equilibria through `|u|=0.81`, and eight deterministic nonequilibrium seeds. The implementation target was compared with a scalar reference in a separate module. Sixty-four selected cases were also run through the exact custom NumPy statevector dilation. Maximum target/reference error was `2.28e-13`, local phase-mass error `2.28e-13`, required phase or mixture momentum residual `2.28e-13`, statevector decoded-target error `3.41e-13`, and probability normalization error `4.45e-16`. The data and parameters are saved under `increment_results/collision_validation/collision-validation-20261201-final/`. A nonnegative input with `u=0.9` was rejected because it produces a negative rest equilibrium population.

The positive `u=±0.5` equilibrium midpoint witness now replaces the previous out-of-domain example in `test_increment.py`; it rules out one fixed stochastic matrix on classical population vectors. Because that convex-mixture argument alone does not address the chosen pure-amplitude encoding, `collision_validation.py` also checks a separate balanced pure-amplitude family whose measured BGK probability is `5/24 + t/2 - t^2/2`. A fixed deterministic CPTP channel's response on this family is a quadratic form in the amplitudes, a linear combination of `1`, `t`, `sqrt(t)`, `sqrt(1-t)`, and `sqrt(t*(1-t))`, which cannot equal that target polynomial for all `t`. This does not exclude postselection, arithmetic ancillas, or hybrid constructions. The physical scope remains a reduced isothermal low-Mach closure, without forcing, capillarity, interface stress, or a validated free-surface model.

### Verification

Pytest 9.2.0 was installed only in the optional environment. The relevant selection passed: `42 passed in 8.27s` across `test_collision_validation.py`, `test_increment.py`, `test_qpu_compile.py`, `test_qpu_transport.py`, and `test_resource_accounting.py`. Touched Python modules passed `py_compile`; `git diff --check` passed. No synthetic counts were presented as physical measurements. Deliverable checksums and the post-validation local commit are recorded in the delivery manifest under `/home/aswa/Downloads/QLBM-Recovery-2026-12-01/`.

## Continuation from `275154e` — finite shots and two-phase model scope

The continuation began from `/home/aswa/research/QLBM-local` at `275154ed5b675d910ab333f29dfb236febac940a`, branch `research/hardware-efficient-qlbm-recovery`. The reported `5142faa` commit and local `research/hardware-efficient-qlbm` branch remain absent. The previously audited local bundle search found no copy of that commit. The recovered ZIP is not represented as the missing branch. The separate parent checkout remains clean at `0cfa33699888b53d93e8dca912ec977ac95357b0` on `research/phase-flux-momentum`. The earlier three untracked generated-result directories were preserved.

`collision_report_audit.py` independently loaded the saved 416 D1Q3 cases and recomputed target, phase-mass, momentum, decoded-channel, normalization, and pure-amplitude witness metrics without importing the collision implementation. All reported metrics matched the artifact (maximum target/reference error `2.2737e-13`; maximum probability normalization residual `4.4409e-16`). The pure-amplitude obstruction remains limited to deterministic fixed CPTP channels without postselection on the stated balanced input family.

`phase_balance_study.py` records 8,192-shot, 512-replicate ideal multinomial trials at mass ratios 1:1, 10:1, 100:1, and 833.33:1 for global and phase-balanced normalization. It retains raw counts and decoded estimates and calculates pooled observed-count Wilson intervals. At 833.33:1, expected global gas count is 9.82 shots versus 4,096 when phase-balanced; mean absolute relative gas-mass error is 26.36% versus 0.872%. Phase-balanced decoding depends on known external phase masses. These data are static-profile sampling results, not a simulator noise model or hardware run. An earlier generated report is preserved and marked superseded because its Wilson interval used theoretical expected counts.

`two_phase_model.py` adds D2Q9 equilibrium, phase mass and volume fractions from reference densities, phase-specific viscosity mapping, a conservative local drag impulse, and an ideal-mixture pressure baseline. Its free-energy chemical potential/Korteweg tensor is a candidate primitive with only a uniform-field smoke check. The saved 288-case sweep matches a separate scalar-loop implementation (maximum absolute error `1.71e-13`), preserves local phase masses (maximum residual `4.55e-13`) and mixture momentum (`4.98e-14`), matches the analytic drag impulse (`4.91e-14`), and keeps every output population positive (minimum `0.01626`). The phase advection-diffusion solver, capillary-force discretization, wetting boundary, and independent spatial reference remain unimplemented.

The 4×4 proxy begins with a 3×2 liquid patch and only four sites per axis. Its interface width is uncalibrated and cannot be separated from wall and bulk effects by refinement on that grid. No larger-grid run or dam-break claim was made. Static-interface, Laplace-pressure, positivity/conservation, wetting, and independent convergence gates are specified in `TWO_PHASE_MODEL_AND_GRID_LIMITS.md`.

The one Runtime account check in this continuation again raised `AccountNotFoundError`; no backend query followed and no job was submitted. Generic compilation remains backend-agnostic. The local user action to configure credentials interactively using IBM's official workflow is recorded in `QPU_SDK_SETUP.md`; no credential contents were accessed.

Focused verification passed with the isolated SDK environment:

```sh
/home/aswa/.venvs/qlbm-quantum-20261201/bin/python -m pytest -q \
  hardware_qlbm/test_collision_validation.py \
  hardware_qlbm/test_finite_shot_increment.py \
  hardware_qlbm/test_increment.py \
  hardware_qlbm/test_qpu_compile.py \
  hardware_qlbm/test_qpu_transport.py \
  hardware_qlbm/test_resource_accounting.py \
  hardware_qlbm/test_phase_balance_study.py \
  hardware_qlbm/test_two_phase_model.py
```

Result: `58 passed in 10.39s`. The new and modified Python modules passed `py_compile`, and `git diff --check` passed. New local backup deliverables, their checksums, and bundle/ZIP verification are recorded in the dated delivery manifest under `/home/aswa/Downloads/QLBM-Recovery-2026-12-01/`.

## Continuation from `e705c93` — synthetic topology-aware compilation

This continuation began on 2 December 2026 from the local recovery branch `research/hardware-efficient-qlbm-recovery` at `e705c93c545303b2405fee149bdd1261e4fc6880`, tracking the same GitHub branch. All new source and results remain under `hardware_qlbm/`; this continuation has not pushed or opened a PR.

Context7 resolved Qiskit as `/qiskit/qiskit` and returned the current transpiler and layout documentation. Context7 did not have a version-specific index for the locally installed Qiskit 2.6.2, so the `transpile`, `CouplingMap`, SABRE layout, and `final_index_layout()` behavior was checked by executing against that local SDK. The experiment uses an explicit generic basis and synthetic coupling maps because a backend Target remains unavailable.

`topology_compile.py` compiles the complete twelve-circuit transport family, both the existing multiplexed-Ry and known-state StatePreparation variants, two hand-defined five-node graphs, and three layout methods (identity, hand-mapped position/velocity adjacency, and SABRE). This yields 144 compiled circuits. It records initial and final mappings, depths, CX/two-qubit counts, terminal measurements, and same-circuit unconstrained generic deltas. It asserts every two-qubit gate follows an edge and compares aligned statevector probabilities with the logical reference. Maximum probability error was `4.33e-14`.

The synthetic study found mean CX counts of 692.5–700 for the existing preparation and 75.5–93 for the known-state alternative. Corresponding CX deltas against unconstrained generic compilation were 272.5–280 and 31.5–49. These deltas are not literal SWAP counts. The hand-mapped layout did not reduce mean CX count; SABRE's improvement was small and depended on the graph. The study is a topology sensitivity proxy only: there is no real backend Target, native gate set, calibration, noise, physical mapping, or QPU measurement. The earlier 96-circuit pilot is preserved and marked superseded by the expanded SABRE report.

Focused verification passed:

```sh
/home/aswa/.venvs/qlbm-quantum-20261201/bin/python -m pytest -q \
  hardware_qlbm/test_collision_validation.py \
  hardware_qlbm/test_finite_shot_increment.py \
  hardware_qlbm/test_increment.py \
  hardware_qlbm/test_qpu_compile.py \
  hardware_qlbm/test_qpu_transport.py \
  hardware_qlbm/test_resource_accounting.py \
  hardware_qlbm/test_phase_balance_study.py \
  hardware_qlbm/test_two_phase_model.py \
  hardware_qlbm/test_topology_compile.py
```

Result: `61 passed in 10.06s`. `topology_compile.py` and its test passed `py_compile`; `git diff --check` passed. The report and QPY circuits are saved at `increment_results/topology_compile/topology-proxy-20261202-final-sabre/`.
