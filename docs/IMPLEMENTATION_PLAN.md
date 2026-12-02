# Implementation Plan — Photonic Engineering Intelligence

Goal: a TRL 2–3 demonstrator for the imec.istart Bulgaria application
(deadline **5 January 2027**). It must show a closed loop for one device
family, the silicon microring resonator (MRR):

```
measured spectra ─► ingestion + provenance ─► parameter extraction
        ▲                                            │
        │                                            ▼
  next design  ◄── constrained optimization ◄── model calibration (+ UQ)
  (PDK GDSII)                                       │
                                                    ▼
                               verification on held-out devices / dies
```

This is a vertical slice through the long-term platform, not a horizontal
build-out. Kubernetes, microservices, fine-tuning, graph memory, and cloud
infrastructure are out of scope.

## Ground rules

- **Provenance first.** Every spectrum is linked to its source dataset,
  process, wafer/die/device, and units. UBC SiP-variability measurements are
  never labelled as CORNERSTONE fabrication data. Calibration benchmarks and
  the CORNERSTONE layout demo stay separate.
- **Raw data is immutable.** Preprocessed and derived values are stored as
  distinct, labelled artefacts.
- **Held-out evaluation.** Calibration quality is reported on devices or dies
  that were not used to fit. Splits are made by die before sampling.
- **Identifiability is explicit.** An intensity-only all-pass ring spectrum
  cannot tell `a` from `t` (under- vs over-coupling). The fit reports this
  ambiguity instead of silently choosing one branch.
- **Approval gates.** Downloading/processing the full UBC dataset, wide
  sweeps, long optimizations, and any FDTD run need explicit approval.

## Steps

Status: ✅ done · 🔄 in progress · ⬜ not started.

| # | Step | Module(s) | Priority | Status |
| - | ---- | --------- | -------- | ------ |
| 0 | Repository foundation | repo root, `pyproject.toml`, `Makefile`, `Dockerfile` | P0 | ✅ |
| 1 | MRR compact model | `simulation/compact_models/` | P0 | ✅ |
| 2 | Measurement data contracts and registry | `experimental_registry/` | P0 | ✅ |
| 3 | Ingestion and preprocessing | `characterization/ingestion.py`, `preprocessing.py` | P0 | ✅ |
| 4 | Resonance parameter extraction | `characterization/parameter_extraction.py` | P0 | ✅ |
| 5 | Model calibration with uncertainty | `optimization/calibration.py` | P0 | ✅ |
| 6 | Verification and specification compliance | `verification/` | P0 | ⬜ |
| 7 | UBC SiP-variability adapter (real data) | `characterization/`, `datasets/` | P0 | ⬜ |
| 8 | Cross-die variability analysis | `optimization/variability.py` | P1 | ⬜ |
| 9 | CORNERSTONE PDK + GDSFactory ring cell | `manufacturing/foundry_pdk/`, `design/planar_pic/` | P0 | ⬜ |
| 10 | Constrained design optimization | `optimization/inverse_design.py` | P0 | ⬜ |
| 11 | Benchmarks, HTML reports, reproducibility | `benchmarks/`, `reports/`, `cli.py` | P0 | ⬜ |
| 12 | AI orchestrator (tool-calling agent) | `orchestrator/` | P1 | ⬜ |
| 13 | Application package | `docs/` | — | ⬜ |

### 0. Repository foundation ✅

- `src/` layout package `photonic_engineering`, Python ≥ 3.11.
- `pyproject.toml`: dependencies, Ruff (Google docstrings), strict mypy,
  pytest. `requirements.txt` pins a reproducible environment.
- `Makefile` targets: `install`, `lint`, `format`, `typecheck`, `test`,
  `check`, `demo`. `Dockerfile` runs the CLI.
- **Done when** `make check` passes on a clean checkout.

### 1. MRR compact model ✅

- All-pass ring transmission
  `T(λ) = |(t − a·e^{−iφ}) / (1 − t·a·e^{−iφ})|²`,
  `φ(λ) = 2π·n_eff(λ)·L / λ` with first-order dispersion
  `n_eff(λ) = n_eff0 − (n_g − n_eff0)(λ − λ0)/λ0`.
- Helpers between physical and spectral quantities: FSR, loaded Q,
  extinction ratio, loss in dB/cm ↔ `a`.
- **Done when** analytic FSR, Q and ER match the model's sampled spectrum in
  tests.

### 2. Measurement data contracts and registry ✅

- Pydantic `MeasurementRecord`: dataset, process (foundry, platform, PDK
  version), wafer/die/device, instrument, temperature, polarization,
  timestamp, units, SHA-256 of the raw file.
- Local registry: one Parquet file per spectrum plus a metadata table,
  append-only, queryable by die/device. DuckDB is deferred until queries
  need it (pandas is enough for hundreds of spectra).
- **Done when** a spectrum round-trips through the registry unchanged and
  re-registering the same raw data is idempotent.

### 3. Ingestion and preprocessing ✅

- CSV ingestion (wavelength + power columns, dB/dBm/linear declared, not
  guessed). Vendor-specific adapters plug in as functions.
- Preprocessing: convert to linear, sort/validate the grid, normalise the
  off-resonance envelope (grating-coupler roll-off) with a robust polynomial
  baseline. The preprocessed spectrum records the method used.
- **Done when** a synthetic spectrum with a parabolic coupler envelope is
  flattened to within 1 % of the bare ring response.

### 4. Resonance parameter extraction ✅

- Locate resonances by dip prominence; fit each with the exact ring model
  (local Lorentzian approximation is not needed with the closed form).
- Report per resonance: λ_res (± std. error), local FSR, loaded Q, ER and
  the unordered `{a, t}` pair (intensity data cannot tell which is which;
  `n_g` needs the ring length and is derived in calibration). Flag non-converged fits
  and fits on bounds.
- **Done when** ≥ 95 % of eligible synthetic spectra (noise, envelope,
  random geometry) are characterised within stated tolerances.

### 5. Model calibration with uncertainty ✅

- Fit a parameter vector θ (`n_eff0`, `n_g`, loss, coupling) of the nominal
  compact model to measured spectra with bounded nonlinear least squares.
- Uncertainty from the Jacobian covariance (scaled by residual variance);
  return 95 % confidence intervals and the parameter correlation matrix.
- Record initial guess, bounds, stopping reason and residual RMS.
- **Done when** calibration recovers synthetic ground truth inside its 95 %
  interval and cuts RMS error vs nominal by ≥ 50 %.

### 6. Verification and specification compliance

- `DeviceSpec` (target λ_res window, min Q, min ER, max loss) and a
  pass/fail report with margins.
- Held-out evaluation: calibrate on a subset of dies, predict spectra/params
  on the rest, report error reduction vs the nominal model.
- **Done when** a synthetic multi-die dataset reports held-out metrics and
  spec compliance per device.

### 7. UBC SiP-variability adapter (real data) — needs approval

- Inspect the repository licence and file formats; download **one die**
  first into `datasets/raw/ubc_sip_variability/` (git-ignored).
- Adapter maps files to `MeasurementRecord` with process provenance set to
  the actual fabrication process stated by the authors.
- Run steps 3–6 on the subset, then request approval for the full dataset.
- **Done when** ≥ 95 % of eligible real spectra are characterised.

### 8. Cross-die variability analysis

- Per-die statistics of extracted width/thickness proxies (λ_res shift,
  n_g); spatial correlation across die coordinates.
- Simple variability model (Gaussian process or hierarchical mean +
  covariance) estimated on train dies, validated on held-out dies.
- Yield estimate for a `DeviceSpec` via Monte Carlo.

### 9. CORNERSTONE PDK + GDSFactory ring cell

- Pin `gdsfactory` and `cspdk`; record PDK name/version in every layout.
- Deterministic ring parametric cell (radius, gap, width) validated against
  PDK limits; GDS export and DRC-style checks available in the open PDK.
- Link to the compact model through the same parameters (SAX model where
  cspdk provides one).

### 10. Constrained design optimization

- Given calibrated parameters and their sensitivities, propose ring
  geometry (radius, gap) that meets a `DeviceSpec` with maximum yield.
- SciPy constrained optimiser first; JAX gradients only if needed.
- Every proposal records objective, constraints, bounds, seed and stopping
  reason, and is DRC-checked before reporting.

### 11. Benchmarks, HTML reports, reproducibility

- `benchmarks/` scripts produce the acceptance metrics below from a config
  file and seed; `reports/` holds generated HTML (plots + tables).
- A run directory stores config, code version (git SHA), dataset hashes and
  results, so a rerun reproduces results within numerical tolerance.

### 12. AI orchestrator

- Expose steps 3–11 as typed tool functions; an LLM agent (local Qwen or an
  existing endpoint, configured by environment variables) plans and calls
  them and writes a narrative summary. The tools are usable without the LLM.

### 13. Application package

- Pitch deck, executive summary, competitive analysis, two videos, and the
  benchmark report link. Customer-interview notes as validation evidence.

## Acceptance criteria (targets, not results)

| Metric | Target | Produced by |
| ------ | ------ | ----------- |
| Real dataset ingested | ≥ 1 | step 7 |
| Device families | 1 (MRR) | steps 1–5 |
| Characterisation success | ≥ 95 % eligible spectra | steps 4, 7 |
| Calibration error reduction | ≥ 50 % vs nominal, held-out | steps 5–6 |
| Statistical evaluation | held-out devices/dies | step 6 |
| Uncertainty | parameter 95 % CIs | step 5 |
| Reproducibility | same config ⇒ same results within tolerance | step 11 |
| Layout | ≥ 1 PDK-based GDSII | step 9 |
| Verification | automated regression tests | all steps |

## Schedule

| Period | Steps |
| ------ | ----- |
| 29 Nov – 6 Dec | 0–3, dataset inspection (7, first die) |
| 7–13 Dec | 4–5 |
| 14–20 Dec | 6–8 |
| 21–27 Dec | 9–10 |
| 28 Dec – 2 Jan | 11–12 |
| 3–4 Jan | 13, submission |
