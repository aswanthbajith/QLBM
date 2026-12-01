# Optional Qiskit SDK setup and local compilation

## Isolated environment

The system Python 3.14.4 and project dependencies were left unchanged. The optional SDK was installed in an environment outside the checkout. Pytest 9.2.0 was added to the same optional environment solely to run the existing pytest-style project tests:

- Bootstrap environment: `/home/aswa/.venvs/qlbm-sdk-bootstrap-20261201`
- Optional SDK environment: `/home/aswa/.venvs/qlbm-quantum-20261201`
- Managed interpreter: CPython 3.13.18
- `uv`: 0.13.10
- Qiskit: 2.6.2
- IBM Qiskit Runtime: 0.52.1
- NumPy in the optional environment: 2.5.5
- pytest: 9.2.0

Exact commands used on this laptop:

```sh
python3 -m venv /home/aswa/.venvs/qlbm-sdk-bootstrap-20261201
/home/aswa/.venvs/qlbm-sdk-bootstrap-20261201/bin/python -m pip install uv
/home/aswa/.venvs/qlbm-sdk-bootstrap-20261201/bin/uv python install 3.13 --install-dir /home/aswa/.local/share/uv/pythons
/home/aswa/.venvs/qlbm-sdk-bootstrap-20261201/bin/uv venv --python /home/aswa/.local/bin/python3.13 /home/aswa/.venvs/qlbm-quantum-20261201
/home/aswa/.venvs/qlbm-sdk-bootstrap-20261201/bin/uv pip install --python /home/aswa/.venvs/qlbm-quantum-20261201/bin/python -r /home/aswa/research/QLBM-local/hardware_qlbm/qpu-requirements.txt
/home/aswa/.venvs/qlbm-sdk-bootstrap-20261201/bin/uv pip install --python /home/aswa/.venvs/qlbm-quantum-20261201/bin/python pytest==9.2.0
```

`qpu-requirements.txt` pins the two optional SDK packages. It is separate from the main `requirements.txt`; using this environment does not alter the original checkout or system Python.

## Reproducible five-qubit compilation

From the repository root, the saved comparison was generated with:

```sh
PYTHONPATH=/home/aswa/research/QLBM-local/hardware_qlbm \
  /home/aswa/.venvs/qlbm-quantum-20261201/bin/python \
  /home/aswa/research/QLBM-local/hardware_qlbm/qpu_compile.py \
  --out /home/aswa/research/QLBM-local/hardware_qlbm/increment_results/native_compile/stateprep-comparison-qiskit-2.6.2-runtime-0.52.1-20261201-final
```

The output directory contains the logical and transpiled QPY circuits for both preparation variants, input/reference records, per-case metrics, and `compilation.json`. The command refuses to overwrite an existing output path.

The 12 cases cover three phase-mass scenarios `(1, 1)`, `(10, 1)`, `(1000, 1.2)` and zero through three uninterrupted periodic-streaming steps. Each step count is a separate circuit initialized from the common classical population field; there is no intermediate measurement or re-preparation between streaming gates.

Compilation settings were generic basis synthesis to `rz`, `sx`, `x`, and `cx`, optimization level 2, seed 17. No backend `Target`, coupling map, layout, or routing constraints were supplied. Therefore `cx` is only a generic basis operation here. Routing swaps, physical mapping, backend-native gate counts, native depth, calibration, noise, and queue status are not measured.

| Preparation | Logical depth/gates | Generic-basis depth | Generic-basis gates | Generic CX |
|---|---:|---:|---:|---:|
| Existing multiplexed controlled-Ry tree | Qiskit untranspiled depth/gates: 23–35 | 961–1,019 | 1,323–1,390 | 402–438 |
| Exact Qiskit `StatePreparation` for the known initial state | Qiskit untranspiled depth/gates: 1–13 | 107–165 | 120–207 | 26–62 |

The alternative's mean generic-CX count is lower by 89.52%. Its maximum ideal Statevector probability error across the 12 cases is `4.34e-14`; its amplitude error after global phase alignment is `9.13e-14`. Existing-circuit probability error was zero at the report's precision. The alternative uses classically known amplitudes, so this is a preparation-cost comparison for this known initial field. It does not show general-purpose state preparation, quantum advantage, or an end-to-end hardware speedup.

## Synthetic connectivity follow-up

After the generic-basis comparison, `topology_compile.py` compiled the complete 12-case circuit family under bidirectional five-node line and ring coupling graphs. It tested identity, hand-mapped position/velocity-adjacent, and Qiskit SABRE starting layouts for both preparation variants, for 144 compiled circuits total. All two-qubit operations were checked against the selected graph and aligned ideal Statevector probabilities agreed with the logical references to maximum absolute error `4.33e-14`.

Across the 12 cases, known-state StatePreparation averaged 75.5–93 CX gates under these topology/layout proxies, compared with 692.5–700 for the existing preparation. The graph-constrained CX delta relative to unconstrained generic compilation was 31.5–49 for the alternative and 272.5–280 for the existing preparation. This delta is not a literal SWAP count. The hand-mapped layout did not improve mean CX count; SABRE's improvement was small and graph dependent. These are synthetic connectivity experiments only, not hardware costs or physical mappings. See [`SYNTHETIC_TOPOLOGY_STUDY.md`](SYNTHETIC_TOPOLOGY_STUDY.md) and its saved per-circuit report/QPY artifacts.

## IBM account and hardware status

The latest one-time IBM Runtime service check again raised `AccountNotFoundError`. No backend list request followed, so there are no verified backend names, connectivity, native gates, calibration, shot limits, availability, queue requirements, or cost details. The account configuration was not opened, printed, copied, or committed. No hardware job was submitted.

### Local action required to unblock backend inspection

On this trusted laptop, first sign in to [IBM Quantum Platform](https://quantum.cloud.ibm.com/), select the account and region that contain an accessible IBM Quantum instance, and create or obtain an API key and instance CRN. IBM's current setup instructions say to save credentials locally from a trusted Python environment; the API key is confidential and the SDK stores saved credentials under the user's home directory, not in this checkout. See IBM's [account setup](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-platform/cloud-setup), [credential saving instructions](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/save-credentials), and [service initialization](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/initialize-account).

Run the following interactively in the isolated SDK environment. The API key is entered through a non-echoing prompt and is never placed in a script, chat, or repository file. The named account becomes the local default, without overwriting an existing saved account:

```sh
/home/aswa/.venvs/qlbm-quantum-20261201/bin/python - <<'PY'
from getpass import getpass
from qiskit_ibm_runtime import QiskitRuntimeService

QiskitRuntimeService.save_account(
    token=getpass("IBM Quantum API key: "),
    instance=getpass("IBM Quantum instance CRN: "),
    name="qlbm-local",
    set_as_default=True,
    overwrite=False,
)
service = QiskitRuntimeService()
print("Account loaded; backend count:", len(service.backends()))
PY
```

If the local name `qlbm-local` already exists, choose another unused name rather than overwriting it, and set that saved account as the default using IBM's documented local workflow. Do not send the key, CRN, saved configuration, or terminal prompt values in chat. Loading/listing backends does not submit a job. After account access is available, backend properties and the complete target-aware resource comparison can be inspected before any execution decision.

The current QPU milestone is therefore **generic compilation locally verified; target-aware compilation and physical execution blocked by external account authorization**. When the account is made available, backend inspection should happen before any submission. Do not submit a paid job without explicit approval.

## Focused verification command

```sh
cd /home/aswa/research/QLBM-local/hardware_qlbm
/home/aswa/.venvs/qlbm-quantum-20261201/bin/python -m unittest -v test_qpu_compile
```

The relevant pytest selection passed: 42 tests across `test_collision_validation.py`, `test_increment.py`, `test_qpu_compile.py`, `test_qpu_transport.py`, and `test_resource_accounting.py`. The command was:

```sh
/home/aswa/.venvs/qlbm-quantum-20261201/bin/python -m pytest -q \
  hardware_qlbm/test_collision_validation.py \
  hardware_qlbm/test_increment.py \
  hardware_qlbm/test_qpu_compile.py \
  hardware_qlbm/test_qpu_transport.py \
  hardware_qlbm/test_resource_accounting.py
```
