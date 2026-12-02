# automated-chip-design-platform

An AI-assisted photonic engineering platform for automated device
characterization, calibration, simulation and design optimization.

The first supported device is the silicon microring resonator: measured
transmission spectra are registered with provenance, resonances are
extracted, and the compact model is calibrated with uncertainty. See
[`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) for the steps
and their status.

## Quick start

```bash
make install   # .venv with pinned dependencies (needs uv)
make check     # ruff lint + format check, mypy --strict, pytest
make demo      # synthetic die: register → extract → calibrate
```

The demo uses **synthetic** spectra only; its output is not a measured
result.

## Layout

```
src/photonic_engineering/
├── experimental_registry/   data contracts + append-only spectrum registry
├── characterization/        ingestion, envelope normalisation, extraction
├── simulation/
│   ├── compact_models/      analytic all-pass ring model
│   ├── electromagnetic/     (planned: mode/FDTD)
│   └── synthetic_measurement.py
├── optimization/            calibration (planned: variability, design)
├── verification/            (planned: specs, held-out evaluation)
├── design/planar_pic/       (planned: GDSFactory ring cell)
├── manufacturing/foundry_pdk/ (planned: CORNERSTONE PDK)
├── orchestrator/            (planned: LLM tool-calling agent)
├── fitting.py               least-squares covariance helpers
└── cli.py                   `photonic-eng` entry point
configs/  datasets/  benchmarks/  experiments/  reports/  tests/  docs/
```

`datasets/`, `experiments/` and `reports/` are git-ignored apart from their
placeholders: raw measurement data and run outputs stay out of version
control.

## Units

Wavelength in nm, ring length in µm, propagation loss in dB/cm of power.
`a` is the round-trip field amplitude and `t` the coupler self-coupling
field amplitude.
