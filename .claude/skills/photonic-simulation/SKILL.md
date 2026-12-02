---
name: photonic-simulation
description: Use for photonic mode solving, FDTD, EME, or circuit simulation, S-parameter models, convergence checks, parameter sweeps, surrogate models, and design optimization or inverse design.
---

1. Keep geometry, materials, solver setup, execution, and post-processing as separate stages. Take geometry from the same PDK cell or cross-section the layout uses, so simulated and fabricated devices match.
2. Record the solver and version, material models and their source, mesh and boundary settings, wavelength range, temperature, and polarization or mode with every result. State units and sign conventions, including the S-parameter port order and time convention.
3. Show convergence for any mesh, domain, or PML setting that affects a reported number. Check physical sanity: passivity, reciprocity where expected, and energy conservation within a stated tolerance.
4. Cache results under a key that covers every input that affects them. Make sweeps and optimizers deterministic through recorded seeds and parameter lists. Record the objective, constraints, bounds, and stopping reason for each optimization. Check optimized designs against PDK design rules before reporting them.
5. Validate a surrogate or compact model against held-out simulations or measurements outside its training points, and state the range where it is valid.
6. Verify with a coarse, fast case. Large 3D FDTD runs, wide sweeps, and long optimizations count as expensive compute and need approval first.
