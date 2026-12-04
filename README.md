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
make ubc-wafer-analysis  # real data: IME wafer, 2074 rings on 34 dies (489 MB download)

make install-layout  # adds the CORNERSTONE PDK / GDS stack (optional, ~200 packages)
make layout-demo     # CORNERSTONE Si220 ring GDS + manifest with model prediction
make design-demo     # max-yield radius/gap for a spec, plus its checked layout

make benchmark-demo  # synthetic + CORNERSTONE suite: run directory + HTML report
make benchmark       # acceptance criteria on all datasets (downloads UBC data)
make benchmark REFERENCE=experiments/benchmarks/<run>  # also check it reproduces
```

A benchmark suite (`benchmarks/*.toml`) runs `photonic-eng` commands into a
run directory under `experiments/benchmarks/`, which records the config,
git SHA, package versions, input and dataset hashes, metrics and acceptance
results, and writes a self-contained `report.html` (also copied to
`reports/`). `photonic-eng compare-runs REF RUN` checks that two runs agree
within the suite's tolerance. `docs/reports/acceptance.html` is a
published copy of an acceptance run, served by GitHub Pages when Pages is
set to deploy from the `/docs` folder (at `<pages-url>/reports/acceptance.html`).

### Orchestrator

The platform's commands are typed tools, usable directly or by an LLM agent
through any OpenAI-compatible endpoint (e.g. a local vLLM or Ollama serving
Qwen):

```bash
photonic-eng tool                       # list the tools and their arguments
photonic-eng tool layout_ring --args '{"radius_um": 10, "gap_um": 0.27}'

export PHOTONIC_LLM_BASE_URL=http://localhost:11434/v1  PHOTONIC_LLM_MODEL=qwen2.5:14b-instruct
photonic-eng orchestrate "Check whether the wafer dies meet ubc_racetrack_check and summarise"
```

Tools that process measured data ask for approval on the terminal (or
take `--approve-all`). Each run writes `transcript.json` (every tool call
and result) and `summary.md` to its workspace under
`experiments/orchestrator/`.

The demo uses **synthetic** spectra only; its output is not a measured
result. The UBC data was fabricated by IME A*STAR (not CORNERSTONE); results
and findings are in the implementation plan, steps 7–8. Outputs go to
`experiments/` (`devices.parquet`, `holdout.json`, `compliance.parquet`;
`modes.parquet` and `variability.json` from `variability`). Set `WORKERS=N`
to spread the per-device analysis over N processes.

```bash
photonic-eng ingest-ubc ARCHIVE.zip --registry DIR [--second-run]
photonic-eng analyze --registry DIR --dataset NAME --output DIR \
    [--tile-mm 2] [--dispersion] [--spec configs/specs/....json] \
    [--usable-band-db 12] [--workers 8]
photonic-eng variability --registry DIR --dataset NAME --output DIR \
    [--repeat-dataset NAME] [--spec ...] [--tile-mm 2] [--workers 8]
photonic-eng layout-ring --radius-um 10 --gap-um 0.27 --output DIR \
    [--coupling-length-um 4] [--straight-length-um 0.6]
photonic-eng design-ring --spec configs/specs/cornerstone_ring_design.json \
    --output DIR [--min-radius-um 10] [--gap-sigma-nm 10] [--seed 0]
```

`layout-ring` needs the `layout` extra (`requirements-layout.txt`, a
separate pinned environment because the stack caps numpy and pydantic below
the core pins). Its layouts are a CORNERSTONE design demonstration; the
model values come from cspdk's semi-analytical models, not measurements, and
the DRC-style checks cover only the PDK's minimum gap and its layer map.
`design-ring` yields are under an assumed fabrication variation (recorded
in `proposal.json`), not measured CORNERSTONE statistics.

## Layout

```
src/photonic_engineering/
├── experimental_registry/   data contracts + append-only spectrum registry
├── characterization/        ingestion (CSV, UBC), normalisation, extraction
├── simulation/
│   ├── compact_models/      analytic all-pass ring model, PDK → model link
│   ├── electromagnetic/     (planned: mode/FDTD)
│   └── synthetic_measurement.py
├── optimization/            calibration, yield-maximising ring design
├── verification/            device specs, held-out evaluation
├── benchmarks/              suites, run directories, metrics, HTML report
├── design/planar_pic/       CORNERSTONE ring cell, GDS + manifest
├── manufacturing/foundry_pdk/ cspdk Si220 identity, KLayout checks
├── orchestrator/            typed tools, OpenAI-compatible LLM agent
├── pipeline.py              per-device and per-dataset analysis
├── fitting.py               least-squares covariance helpers
└── cli.py                   `photonic-eng` entry point
configs/  datasets/  benchmarks/ (suite TOMLs)  experiments/  reports/  tests/  docs/
```

`datasets/`, `experiments/` and `reports/` are git-ignored apart from their
placeholders: raw measurement data and run outputs stay out of version
control.

## Units

Wavelength in nm, ring length in µm, propagation loss in dB/cm of power.
`a` is the round-trip field amplitude and `t` the coupler self-coupling
field amplitude.
