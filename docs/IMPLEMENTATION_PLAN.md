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
| 6 | Verification and specification compliance | `verification/`, `pipeline.py` | P0 | ✅ |
| 7 | UBC SiP-variability adapter (real data) | `characterization/ubc_sip_variability.py` | P0 | ✅ |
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
  For broadband sweeps (`--dispersion`), also fit group-index dispersion
  `dn_g/dλ` and coupler dispersion `dt/dλ` (added in step 7, see findings).
- Relative mode orders come from the resonance spacing; only the reference
  order comes from the nominal design. A nominal FSR more than 20 % from the
  measured one is rejected as an inconsistent design.
- Uncertainty from the Jacobian covariance (scaled by residual variance);
  return 95 % confidence intervals and the parameter correlation matrix.
- Record initial guess, bounds, stopping reason and residual RMS.
- **Done when** calibration recovers synthetic ground truth inside its 95 %
  interval and cuts RMS error vs nominal by ≥ 50 %.

### 6. Verification and specification compliance ✅

- `DeviceSpec` of inclusive `Limit`s on any summary quantity (JSON in
  `configs/specs/`), with per-device status `pass` / `fail` /
  `not_evaluated` and signed margins.
- Held-out evaluation: groups (dies, or spatial tiles on a single die) are
  wholly train or test. A population model from calibrated train devices is
  compared with the nominal model on test devices: n_g, loss, coupling, Q,
  resonance detuning, transmission RMS. `n_eff` is averaged and compared
  modulo λ0/L, since mode order is ambiguous.
- `photonic-eng analyze` writes `devices.parquet`, `holdout.json` and
  `compliance.parquet`.
- **Done:** `make demo` (6 synthetic dies with a process bias from design
  intent) reports held-out reductions of 51–78 % on n_g, loss, coupling and
  Q and per-device compliance.

### 7. UBC SiP-variability adapter (real data) ✅

- Source: `lukasc-ubc/SiP-variability` (MIT), archive
  `A1-waferS3-1-chip10_1st_run_TE_in_2_out_1_3` — the 371-ring chip of the
  OFC 2014 paper. Fabricated by IME A*STAR, **not** CORNERSTONE.
  `make ubc-data` downloads it (68 MB, Git LFS) and verifies its SHA-256.
- Adapter reads the archive in memory: wavelength m → nm, detector channel 1
  (through port; channel 2 is at the noise floor) in dBm, on-chip x/y in µm,
  MAT-file timestamp, design geometry from the paper. Compact-model priors
  are marked as priors in the code.
- `make ubc-analysis` ingests and analyses it with 2 mm spatial tiles.
- **Done:** 366/371 devices (98.7 %) calibrated, converged and off bounds.

#### Findings on the real chip (2 Dec 2026)

| Quantity | Result | Reference |
| -------- | ------ | --------- |
| Loaded Q (resonance nearest 1550 nm) | median 19.6k, p5–p95 12.1k–22.1k | paper: 10–30k |
| FSR | median 6.70 nm | paper: ~7 nm |
| n_g | median 4.250, p5–p95 4.230–4.261 | paper: 4.22–4.27 |
| dn_g/dλ | 1.55·10⁻⁴ /nm (p5–p95 1.4–2.0·10⁻⁴) | — |
| dt/dλ | −3.3·10⁻⁴ /nm | — |
| Loss (over-coupled branch) | median 7.4 dB/cm; 45 devices > 15 dB/cm | — |
| Per-device RMS reduction vs nominal (same spectrum) | median 64 % | target ≥ 50 % |

Held-out (145 devices in 10 tiles; model from 221 devices in 22 tiles),
mean absolute error, nominal → calibrated: n_g 0.054 → 0.0072 (−87 %), loss
7.3 → 3.6 dB/cm (−51 %), Q 4.3k → 1.8k (−58 %), self-coupling −32 %,
resonance detuning 1.98 → 1.48 nm (−26 %), transmission RMS +19 % (worse).

What the data changed, and why:

1. **Detection threshold 3 → 2 dB.** Normalised noise σ ≈ 0.009; thresholds
   of 1.5–2 dB characterise all devices, 3 dB missed shallow mid-band dips.
2. **FSR across missed dips** is the spacing divided by the number of FSRs
   it spans, and **mode orders follow the spacing**: rounding each
   resonance independently failed on 30 % of devices.
3. **Group-index dispersion.** A linear `n_eff(λ)` misplaces band-edge
   resonances by up to 0.022 nm (≈ 28 % of a linewidth); the quadratic term
   reduces this to 0.004 nm, below the 10 pm sampling.
4. **Coupler dispersion** explains the Q drop from ~26k to ~15k across the
   band, and breaks the `a`/`t` ambiguity: the smaller amplitude falls with
   wavelength (coupling), the larger stays flat (loss), so the over-coupled
   branch is supported by the data, not just by the prior.

Open issues:

- **Resonance position does not transfer across the chip.** Wavelength
  variation exceeds the FSR (as the paper reports), so a chip-wide model
  predicts λ_res no better than chance (mean |detuning| ≈ FSR/4), and
  spectral RMS on held-out devices is worse than nominal because sharp,
  correctly shaped dips sit in the wrong place. A spatial model (step 8)
  must predict λ_res within a linewidth before held-out spectral RMS can
  improve.
- 5 devices pin the coupler-dispersion bound (4 at y ≈ 24.1–24.7 mm, the
  chip's top edge); p95 residual is 0.11 (median 0.025): some spectra have
  features the model lacks (e.g. backscatter splitting, envelope ripple).
- The loss median (7.4 dB/cm) is high for strip waveguides; 10 pm sampling
  of 0.08 nm-wide dips and the constant-loss assumption may bias it.
  Independent loss data (cut-back) would settle it.
- Absolute `n_eff` is a prior-dependent branch; only `n_eff` mod λ0/L is
  measured.

### 8. Cross-die variability analysis

- **Consistent mode assignment across devices** via the n_g–λ_res
  correlation (OFC 2014 method), so resonance wavelengths are comparable
  chip-wide.
- Spatial model of λ_res, n_g and Q on chip 10 (distance-correlated, e.g.
  Gaussian process on x/y), validated on held-out tiles: success means
  predicting λ_res within a linewidth, which also makes held-out spectral
  RMS meaningful.
- Cross-die: the OE 2017 dataset `IME_A4_2015_02` (2074 racetracks on 34
  dies, 489 MB) — a different design, so it needs its own nominal design
  from the paper. Dies then become the held-out unit.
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

| Period | Steps | Status |
| ------ | ----- | ------ |
| 29 Nov – 6 Dec | 0–7 | ✅ done 2 Dec |
| 7–13 Dec | 8 | ⬜ |
| 14–20 Dec | 9–10 | ⬜ |
| 21–27 Dec | 11 | ⬜ |
| 28 Dec – 2 Jan | 12, 13 draft | ⬜ |
| 3–4 Jan | 13, submission | ⬜ |
