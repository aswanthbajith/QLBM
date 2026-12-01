# Local hardware research baseline audit

Audit performed before new edits on 1 December 2026. All project operations were local; no fetch, push, or remote mutation was performed.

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
