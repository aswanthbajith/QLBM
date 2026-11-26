# Milestone 30 — SI calibration and independent physical validation

## Status: numerically verified candidate, NOT a validated water–air dam break

The fixed-point macro circuit, dual-rail collision and streaming from M29 are unchanged. `run.py` calibrates the same geometry for an illustrative 10 cm initial water-column height, g=9.81 m/s², water/air density 998/1.2 kg/m³, dynamic viscosity 0.001/0.000018 Pa·s, surface tension 0.072 N/m. This uses the existing pressure/force model and conservative phase limiter. At 32×16×16 cells (XYZ), dx=9.615 mm, dt=0.247508 ms, nominal Re=98847 and Bo=1358. The liquid relaxation time is extremely close to 0.5 (0.500008047); finite-amplitude stability is not generally guaranteed. The diffuse interface thickness parameter is 3 cells, or 28.85% of the initial column height, and must be reduced in a separate resolution/interface convergence study. No turbulence model is introduced; a high nominal Re is not evidence of resolved turbulence.

## Results
- Full 1280-step gate-subroutine and classical-reference runs on the same 8192 cells complete; the maximum saved phase RMSE is 2.1312e-9 and there are no disagreements in the alpha>=0.5 classification over 21 matched snapshots. Raw phase mass remains conserved to roundoff-level accumulation. No physical quantum hardware or new quantum operator is claimed.
- Coarse reference uses 16×8×8 cells with equivalent physical scale, interface thickness, nominal mobility and matched physical duration. Final front differs by 0.481 H (16.1% of fine-grid front); centre-of-mass height differs by 25.6%. This is a grid-sensitivity comparison, not grid convergence. The fine front index 31 denotes the most downstream thresholded liquid cell; the downstream wall is at x=32 and is not wetted at alpha>=0.5 in this run. Wall-adjacent pressure is not wall impact load.
- Exact linearized homogeneous shear eigenmode recovers water and air viscosity within 0.33% at wavelength 32 cells. Frozen-interface layered Poiseuille at 32 cells and tanh width 1.5 has 0.59% velocity profile L2 error; sharp interface error is 39.53%. Experimental harmonic-face stress correction lowers sharp-interface error to 5.03% at 32 cells and 2.44% at 64, but worsens some resolved-interface cases. It is not adopted in the 3D solver. Arithmetic-face variant is unstable in the sharp-interface shear spectrum. These are linear steady-state tests, not experimental measurements.
- Zero-initial-pressure spherical droplet tests (16^3 R=5 and 24^3 R=8) have late-window mean pressure-jump errors of 5.29% and 31.47%, and late-window pressure variation 1.74% and 15.60% of theoretical pressure. Unwanted velocity remains. The two droplets have different relative diffuse widths/confinement, so this is not a grid convergence study. Neither the pressure jump nor an equilibrium velocity is imposed.
- `acceptance.json` records separate numerical and physical checks. All numerical checks pass; physical acceptance fails. No experimental comparisons or consistent material momentum conservation proof yet. Do not present the results as physically validated water–air impact dynamics.

## Reproduction
From `experiments/quantum_dam_break`, with the historical Python environment:
```
bash milestone30/reproduce.sh
# optional complete regression
bash milestone30/reproduce.sh --full-regression
```
`run.py` supports `--refine .5`, `--refine 1` and finer power-of-two geometries, though only the first two are tested here. `--height` changes the illustrative physical scale; this is not a fitted experimental geometry. `benchmarks.py` produces independent physical diagnostics; `render.py` makes computed field images/animations and comparison figures (use `--mode reference` for reference animations). ParaView: open `results/gate_1/dam_break.pvd`. All fields are lattice quantities except the explicitly labelled time and SI mapping. `SOURCE_AUDIT.md` documents literature and assumptions.

## Next priority
Implement a consistent discrete material mass flux and momentum flux for the conservative Allen–Cahn update, use a genuinely balanced capillary/pressure force, then repeat layered flow, static droplet, mesh/interface convergence, and independent experimental dam-break front and pressure validation. Keep M29 reproducible. Do not adopt the harmonic-face correction outside its tested shear case or convert additional classical physics until these checks are satisfactory. 
