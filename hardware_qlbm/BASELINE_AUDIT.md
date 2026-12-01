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
