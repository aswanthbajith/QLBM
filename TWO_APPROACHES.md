# Two-phase QLBM delivery

This release preserves two complementary implementations in the existing QCFD-Lab project. Approach 1 is a practical hybrid solver. Approach 2 is a reversible population-register evolution reference. Their computations have different circuit boundaries and different resource costs, so their numerical results should be read separately.

## At a glance

| | Approach 1: hybrid solver | Approach 2: continuous reversible reference |
|---|---|---|
| Implementation | M37 connected interface circuit in the M36/M27 dam-break solver | `qlbm.multiphase` coupled D3Q19/D3Q7 timestep oracle |
| Population storage | Host arrays between steps | Signed fixed-point words in retained population banks |
| Quantum-circuit work | Reversible arithmetic and interface-source subcircuits; other solver stages and data movement include host computation | Reversible Boolean gate network for collision, phase–momentum coupling, streaming, boundaries, and register routing |
| Fresh reduced demonstration | 512 cells, 128 steps, 40 fractional bits | 512 cells, 128 steps, 40 fractional bits |
| Fresh demonstration outcome | Front 5→6 cells, wetted width 4→6 cells; phase-mass drift below `4.0e-13`; maximum population difference from classical run `8.1e-12` | Front 5→6 cells, wetted width 4→6 cells; zero integer-reference disagreements and phase-mass drift; phase RMSE from floating reference `8.48e-11` |
| Physical quantum hardware | None | None |

The fresh Approach 1 run uses the existing reversible material arithmetic's supported calibrated viscosity, `2.682408846068862e-6`, with density ratio 4:1, constant viscosity, gravity, and zero surface tension. Approach 2 uses the frozen preset `Physics.primary_validation()` with viscosity `0.01`. The old material arithmetic has a narrower calibrated viscosity range, so these two demonstrations do not share an identical viscosity value. They use the same reduced geometry and core physical features, while their timestep algebra differs. Cross-approach field differences therefore do not isolate a quantum effect. The historical M37 full-grid run is a separate record with its original water–air parameterization.

## What the quantum execution means

Both approaches use gate-level reversible arithmetic implemented and evaluated by classical software. Approach 1 decodes circuit outputs into classical population arrays as it advances. The fresh 128-step hybrid demonstration compares that path to the classical solver at every step.

Approach 2 initializes its population banks once, applies the coupled timestep oracle 128 times without reading intermediate population banks, checks the endpoint and retained input bank, and executes the inverse schedule to check register restoration. The production-sized demonstration uses the repository's custom packed Boolean-gate simulator on computational-basis data. It does not simulate a full superposition statevector. Small superposition and native-Qiskit circuit checks are separate tests and do not establish superposed 128-step grid evolution.

The saved outputs establish numerical agreement for the stated discrete experiments. They do not establish execution on quantum hardware, quantum advantage, grid convergence, or agreement with laboratory dam-break measurements. No claim is made that nonlinear fluid evolution is impossible on quantum computers. This reversible implementation stores input information while computing each update into output banks, which preserves unitarity at substantial resource cost.

## Reproduce the demonstrations

Use Python 3.12. From the repository root, install the source and optional CPU, multiphase, and development dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[cpu,multiphase,dev]"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/experiments/quantum_dam_break"
```

Run Approach 1 and render its initial/final phase plot:

```bash
python -m milestone37.reduced_demo --shape 4 8 16 --steps 128 --bits 40
python -m phase_flux_momentum.visualize_reduced \
  experiments/quantum_dam_break/milestone37/results/hybrid_reduced_4x8x16_128_fields.npz \
  experiments/quantum_dam_break/milestone37/results/hybrid_reduced_4x8x16_128.png
```

Run Approach 2 and render its corresponding plot:

```bash
python -m phase_flux_momentum.reduced_scope \
  --shape 4 8 16 --steps 128 --bits 40 \
  --output experiments/quantum_dam_break/phase_flux_momentum/results/reduced_scope_4x8x16_128_40.json \
  --field-output experiments/quantum_dam_break/phase_flux_momentum/results/reduced_scope_4x8x16_128_fields.npz
python -m phase_flux_momentum.visualize_reduced \
  experiments/quantum_dam_break/phase_flux_momentum/results/reduced_scope_4x8x16_128_fields.npz \
  experiments/quantum_dam_break/phase_flux_momentum/results/reduced_scope_4x8x16_128.png
```

The reduced demonstrations can also be shortened by changing `--steps`. Approach 2's checked-in JSON includes the full logical resource estimate for the 128-step retained-history schedule. The historical M37 acceptance and comparison records are in [the M37 archive](experiments/quantum_dam_break/milestone37/results/historical_3d_1280/). The saved M36 and M37-prefix arrays in the source tree support its historical comparator tests.

Run the available finalization regressions, including the M37 source and saved comparison fixtures:

```bash
python -m pytest -q \
  experiments/quantum_dam_break/milestone37/tests \
  experiments/quantum_dam_break/phase_flux_momentum/tests \
  experiments/quantum_dam_break/coherent_evolution/tests \
  experiments/quantum_dam_break/milestone38/tests
```

The finalization run passed 90 tests across these four test directories. The inherited full historical suite recorded 421 passes and 16 optional skips in the M37 report. The fresh run here reproduces the 26 focused M37 tests and the 64 Approach 2 and framework tests.

## Resource limits

| Measurement | Approach 1 | Approach 2 |
|---|---:|---:|
| Fresh demo logical gate total | M37 local 48-bit source circuit: 1,034,751 gates per cell evaluation, including 464,202 Toffoli gates | Forward 128-step oracle schedule: 621,217,299,456 CNOT and 368,439,459,840 Toffoli gates |
| Fresh demo logical-qubit total | Not audited end-to-end for the hybrid host solver | 95,311,872 logical qubits for 129 history banks and workspaces |
| Circuit depth | M37 source circuit dependency-depth estimate: 690,457 | 1,228,978,816 depth bound for the 128-step schedule |
| Final data read | Host population arrays are available after each hybrid step | 572,416 population bits in the recorded endpoint output |

The M37 local-circuit figures are not a whole-solver quantum resource total. The Approach 2 figures include its retained history banks and reversible work. The experiment also executed the adjoint for register-restoration validation, which adds another 128 oracle applications and approximately doubles the forward gate count for that validation run. The reported forward cost does not include initial-state preparation. Neither figure includes a physical device's error-correction overhead, routing overhead, or noise-related repetition. No quantum advantage has been measured.

## Development status and future directions

Both paths are numerical research implementations with reproducible small-grid demonstrations. Approach 1 also retains its historical 1,280-step, 8,192-cell M37 run and regression record. That run's numerical comparisons passed, while its physical-acceptance report identified unresolved grid-sensitivity and interfacial-stress findings.

Amplitude-based quantum evolution and quantum-native nonlinear operators remain future research directions. They are not part of these delivered implementations. The present Approach 2's storage and gate costs are limitations of this concrete reversible reference design, not a proof that other quantum encodings or nonlinear algorithms cannot work.
