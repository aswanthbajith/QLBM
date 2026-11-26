# Scientific basis for M37

The production circuit reuses the M35 D3Q19 stencil, the M36 full-width squared norm and threshold, and the signed multiplier from interface_source. Additions and subtractions use the existing adaptation of the Cuccaro ripple-carry construction. The new square-root and division stages use explicit compare/subtract/restore operations compiled to X, CNOT and Toffoli gates.

Cuccaro, Draper, Kutin and Moulton describe the underlying addition construction. [A new quantum ripple-carry addition circuit](https://arxiv.org/abs/quant-ph/0410184)

Kupryianau and Niemiec study a different non-restoring square-root circuit and its resource costs. M37 implements a restoring bit-selection construction. Its root and quotient can each be checked with Python integer arithmetic, and it uses the existing gate representation without a new circuit framework. [Qrisp Implementation and Resource Analysis of a T-Count-Optimised Non-Restoring Quantum Square-Root Circuit](https://arxiv.org/abs/2507.12603)

Zhan, Chai and Shi provide the physical motivation for checking consistency of mass and momentum transport in a two-phase phase-field method. M37 examines the current model's grid sensitivity and sharp-interface shear traction through explicit numerical experiments. Those experiments show that a physical correction remains necessary. [Consistent and conservative phase-field based lattice Boltzmann method for incompressible two-phase flows](https://arxiv.org/abs/2111.00847)

The input to the connected circuit is 19 signed phase words at a specified cell. Classical neighbor gathering, quantization, loading and final decoding are included in the measured end-to-end cost. The source register carries a fixed rational scale that includes the constant interface width. All reported execution uses classical simulation of computational-basis gates. The sparse complex-amplitude audit tests four branches with a separate simulator.
