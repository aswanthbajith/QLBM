# Reversible D3Q7 phase-source projection

The optional SourceDamBreak backend replaces the phase-source projection inside the M36 collision step. The host supplies the normal vector and the M36 sharpening coefficient. For each component, the circuit preserves the input words, computes their signed product, rounds once, writes the positive and negative outputs and clears arithmetic scratch. The zero rest source and the D3Q7 weights of one eighth are expressed by output layout and decoding. One circuit is reused for x, y and z. This is a classical bit-packed computational-basis simulation. There is no physical device run.

At precision k=48 the two signed inputs are rounded to ticks with numpy.rint. The product output in ticks is floor((A*B+2^(k-1))/2^k). Multiplication uses signed shift-and-add and Cuccaro ripple-carry adders. The normal component domain is [-1,1] and the absolute sharpening coefficient must be below 1.99. The integrated production case uses xi=3. The simulator uses integer bit planes to batch gates across cells. Host division by 8*2^k is exact binary scaling. Interface normalization, the conservative limiter and capillary acceleration remain host computations.

From qlbm-main/experiments/quantum_dam_break with NumPy and Numba installed:

    export OPENBLAS_NUM_THREADS=1
    python -m interface_source.audit milestone36/results/gate_1
    python -m interface_source.run --max-steps 64
    python -m interface_source.compare interface_source/results/gate_1_prefix_64 milestone36/results/gate_1

Omit --max-steps to run the complete candidate trajectory. The unmodified M36 algorithm remains the default in milestone36.run. audit.json documents local circuit checks across the saved trajectory. comparison.json records the fresh integrated test horizon.
