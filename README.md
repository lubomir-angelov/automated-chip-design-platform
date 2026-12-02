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
make demo          # synthetic multi-die: calibrate, hold out dies, check a spec
make ubc-analysis  # real data: UBC SiP-variability chip (371 rings, 68 MB download)
```

The demo uses **synthetic** spectra only; its output is not a measured
result. The UBC data was fabricated by IME A*STAR (not CORNERSTONE); results
and findings are in the implementation plan, step 7. Outputs go to
`experiments/` (`devices.parquet`, `holdout.json`, `compliance.parquet`).

```bash
photonic-eng ingest-ubc ARCHIVE.zip --registry DIR
photonic-eng analyze --registry DIR --dataset NAME --output DIR \
    [--tile-mm 2] [--dispersion] [--spec configs/specs/....json]
```

## Layout

```
src/photonic_engineering/
├── experimental_registry/   data contracts + append-only spectrum registry
├── characterization/        ingestion (CSV, UBC), normalisation, extraction
├── simulation/
│   ├── compact_models/      analytic all-pass ring model
│   ├── electromagnetic/     (planned: mode/FDTD)
│   └── synthetic_measurement.py
├── optimization/            calibration (planned: variability, design)
├── verification/            device specs, held-out evaluation
├── design/planar_pic/       (planned: GDSFactory ring cell)
├── manufacturing/foundry_pdk/ (planned: CORNERSTONE PDK)
├── orchestrator/            (planned: LLM tool-calling agent)
├── pipeline.py              per-device and per-dataset analysis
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
