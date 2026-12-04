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
| 8 | Cross-die variability analysis | `optimization/variability.py` | P1 | ✅ |
| 9 | CORNERSTONE PDK + GDSFactory ring cell | `manufacturing/foundry_pdk/`, `design/planar_pic/` | P0 | ✅ |
| 10 | Constrained design optimization | `optimization/inverse_design.py` | P0 | ✅ |
| 11 | Benchmarks, HTML reports, reproducibility | `benchmarks/`, `reports/`, `cli.py` | P0 | ✅ |
| 12 | AI orchestrator (tool-calling agent) | `orchestrator/` | P1 | 🔄 |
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

Update from step 8:
- The first open issue was answered: no model can place λ_res within a
  linewidth, because the device-scale nugget is 6–11 linewidths.
- With `--usable-band-db 12` (now in `make ubc-analysis`), 370/371
  devices characterise (was 366). Held-out tile reductions are n_g 87 %,
  Q 53 %, self-coupling 18 % and resonance detuning 25 %. **Loss is 49 %
  (was 51 %),** within the 4 dB/cm loss repeatability.

### 8. Cross-die variability analysis ✅

- **Data:** OE 2017 wafer `IME_A4_2015_02` (`make ubc-wafer-data`, 489 MB,
  SHA-256 checked). It has 2074 racetracks on 34 dies, 61 per die, with
  in-die layout coordinates. It is the same design as chip 10 (R = 12 µm,
  Lc = 4.5 µm, gap 200 nm, 500 × 220 nm), so it uses the same nominal
  design. A second run re-measured dies 2, 3, 5 and 6. The runs are
  separate datasets. The archive has no die-to-wafer position map.
- **Usable band** (`--usable-band-db 12`): the wafer sweeps 1480–1580 nm,
  past the coupler passband, into the noise floor. Analysing only where the
  envelope is within 12 dB of its peak took characterisation from 86.3 %
  to 99.2 % (10–15 dB is a plateau). Chip 10 went from 98.7 % to 99.7 %.
- **Robustness:**
  - A non-finite fit Jacobian (a·t → 1 on a noise dip) now gives NaN
    covariance instead of an SVD crash.
  - A dip fit that fails numerically is skipped.
  - A spectrum too short to normalise is a per-device error.
  - Each of these had aborted a whole batch.
- **Speed:** `--workers N` runs devices in spawned processes with
  single-threaded BLAS. 2074 devices took 21 s with 16 workers, against
  9.5 min threaded serially. The results do not depend on N (tested).
- `optimization/variability.py`, `photonic-eng variability`,
  `make ubc-wafer-analysis`:
  - **Mode assignment** (OFC 2014 / OE 2017): remove the width-induced
    λ–n_g line to get λ′, find the mode cluster centre as a circular mean
    on the FSR, and keep each device's resonance nearest it. Centring on the
    nominal 1544.25 nm instead split the wafer across two modes (its
    cluster sits 2.9 nm lower, near the FSR/2 boundary).
  - **Δw, Δh** with the paper's sensitivities (Eq. 4), flagged outside
    its validated ±20 / ±10 nm range.
  - **Variance components** (between and within die), and a semivariogram.
  - **Spatial model:** a Gaussian process (exponential kernel plus nugget),
    with the kernel shared across dies, scored on 2 mm held-out tiles.
  - **Monte Carlo yield:** normal in (n_g, ln loss, t) on training dies,
    checked on held-out dies.
  - **Repeatability** between the two runs.

#### Findings (2 Dec 2026)

Width and height deviations, against the paper's Table 1 (core 80 % of
the mode window, 1679 devices):

| | This work | OE 2017 |
| --- | --- | --- |
| Δw | 7.74 ± 4.40 nm | 7.71 ± 3.86 nm |
| Δh | −1.59 ± 0.81 nm | −1.72 ± 1.32 nm |
| Die 20 Δw range | 3.8 … 9.2 nm | 3.2 … 9.1 nm |
| Die 20 Δh range | −2.7 … −1.0 nm | −3.0 … −0.4 nm |

The means agree. The spreads differ in opposite directions, plausibly
because our n_g comes from a multi-resonance fit rather than one FSR.

Wafer, between-die σ against within-die σ:

| Quantity | Between die | Within die |
| --- | --- | --- |
| λ_res | 2.81 nm | 1.57 nm |
| n_g | 0.0073 | 0.0031 |
| Δw | 4.4 nm | 1.9 nm |
| Δh | 0.82 nm | 0.68 nm |

Most variation is between dies.

Spatial model on held-out 2 mm tiles, mean absolute λ_res error:

| | Global mean | Die mean | GP | GP 95 % coverage |
| --- | --- | --- | --- | --- |
| Wafer | 2.42 nm | 1.11 nm | **0.68 nm** | 0.953 |
| Chip 10 | 2.77 nm | — | **1.20 nm** | 0.924 |

The fitted correlation length is 4.6 mm on the wafer, inside the 4–5 mm
range the literature reports for IME 248 nm processes (OE 2017, Table 3).

Repeatability (161 devices measured in both runs):
- λ_res: 3 pm, after a per-die offset of up to 0.13 nm (stage
  temperature).
- n_g: 0.0007; t: 0.004.
- **Loss: 4.1 dB/cm.**

Held-out **dies** (wafer, 24 train / 10 test), calibrated against nominal:
n_g −67 %, loss −58 %, Q −74 %, t −46 %.

Yield of `ubc_racetrack_check.json` (Q ≥ 11k, ER ≥ 8 dB):
- Predicted 37.7 %; the training dies observe 39.6 %.
- Held-out dies observe 30.8 ± 5.7 % (die-clustered). Across 5 splits the
  gap is 0.0–2.5 standard errors.
- A per-device binomial error (± 1.9 %) would understate the uncertainty,
  since most variation is between dies.

What this changes:

1. **"Predict λ_res within a linewidth" is not achievable on these
   chips.** Neighbours 60–250 µm apart differ by ≈ 1.1–1.3 nm RMS. That is
   a nugget of σ ≈ 0.73 nm on both datasets, 6–11 linewidths and 250× the
   3 pm repeatability, so it is fabrication variation, not noise. The GP
   reaches the nugget (0.68 nm MAE) with calibrated intervals. Only
   20 % (wafer) and 5 % (chip 10) of held-out devices land within a
   linewidth. Held-out spectral RMS therefore stays worse than nominal and
   is not a useful metric for resonance position. Designs must budget a
   tuning range of a few nm.
2. **Loss is the least reliable fitted parameter.** Its 4.1 dB/cm
   repeatability is a third of the held-out error. Measured loss spreads
   overstate fabrication spread.
3. **Chip 10 extrapolates the geometry model.** Chip 10 (n_g 4.250 against
   4.175 on the wafer) maps to Δw ≈ −32 nm, outside the validated
   ±20 nm. Its Δw and Δh are flagged, not reported as widths; its λ_res
   statistics stand.
4. For step 10: the wafer's σ(Δw) is 4.7 nm in total and 1.9 nm within a
   die, against the 10 nm gap σ assumed for CORNERSTONE. These are IME
   numbers, so they show the method and are not CORNERSTONE statistics.

### 9. CORNERSTONE PDK + GDSFactory ring cell ✅

- `cspdk==2.1.0` / `gdsfactory==9.51.0` as the optional `layout` extra,
  locked in `requirements-layout.txt` (`make install-layout`). The stack is
  ~200 packages and caps numpy (2.4.6) and pydantic (2.13.5) below the core
  pins, so the core environment stays as it was.
- `foundry_pdk/cornerstone.py` activates `cspdk.si220` and reads layers,
  the `strip_cband` width (0.45 µm), minimum gap (0.2 µm, CORNERSTONE 50th
  call, Table 6) and minimum bend radius (5 µm) from the PDK.
- `design/planar_pic/ring.py`: `RingDesign` (radius, gap, coupler length,
  straight length, µm) validated at the cell boundary against those limits
  and the 1 nm grid; a cell named after its parameters wrapping cspdk's
  `ring_single`; GDS plus a JSON manifest (design, PDK name/version, ports,
  GDS SHA-256, checks, model prediction). The GDS is byte-identical across
  runs.
- `foundry_pdk/drc.py`: cspdk ships no DRC deck, so KLayout checks the one
  rule the PDK states (WG space ≥ 0.2 µm) and that every layer is declared,
  reporting rule, layer and bounding box. Not a foundry sign-off.
- `compact_models/cornerstone_ring.py`: `RingDesign → RingParameters`
  through cspdk's SAX models (strip n_eff 2.38, n_g 4.30, 3 dB/cm; self-
  coupling and dt/dλ from the coupler table), refusing to extrapolate the
  table. The analytic model reproduces the SAX circuit solve of the same
  netlist to |ΔT| < 10⁻³ (once both use gdsfactory's 1 nm-rounded bend
  lengths).
- `photonic-eng layout-ring` / `make layout-demo`.
- **Done:** R = 10 µm, gap 0.27 µm → 0 violations; model: FSR 7.76 nm,
  Q 22k, ER 1.7 dB, t = 0.974 at 1550 nm.

Deviations and limits:

- Waveguide width is not a cell parameter: it is fixed by the PDK
  cross-section, and the coupling table only covers that width.
- cspdk calls its coupler model semi-analytical and not foundry-validated,
  so these numbers are design priors, not CORNERSTONE measurements. The
  default design is strongly over-coupled (ER 1.7 dB): step 10 should choose
  the gap.

### 10. Constrained design optimization ✅

- `optimization/inverse_design.py`: choose radius and gap of a
  `RingDesign` to maximise the yield of a `DeviceSpec` on Q, ER, FSR, loss
  or self-coupling at 1550 nm.
- Device model: the step 9 PDK link. Fabrication: `ProcessVariation`. Each
  device's gap error goes through the PDK coupling table, so steep, narrow
  couplers are penalised; loss and n_g spread are added on top. **No
  CORNERSTONE data exists here, so the defaults (σ_gap 10 nm, σ_loss
  0.5 dB/cm, σ_ng 0.01) are labelled assumptions.** The UBC calibration
  (IME, 500 nm width) is deliberately not substituted.
- Optimiser: SciPy differential evolution (bounded, seeded, deterministic).
  It runs on a logistic-smoothed yield over 200 fixed samples, which also
  centres the design inside a 100 % plateau. The reported yield is the hard
  pass fraction on 2000 independent samples (seed + 1), with its binomial
  error.
- The result is snapped to the 1 nm grid and validated against the PDK.
  `photonic-eng design-ring` / `make design-demo` then writes the layout,
  runs the checks and saves `proposal.json`: objective, spec, variation,
  bounds, seed, stopping reason, iterations, yield, nominal margins,
  parameters on a bound, and the layout hash and check results.
- **Done:** spec `configs/specs/cornerstone_ring_design.json` (Q ≥ 15k,
  ER ≥ 10 dB, FSR ≥ 6 nm), radius ≥ 10 µm → R = 10.655 µm, gap 0.407 µm,
  yield 99.2 ± 0.2 % (converged in 21 generations, ~3 s), 0 check
  violations. The step 9 default (R 10 µm, gap 0.27 µm) yields 0 %.

Limits:

- The model has no bend-radiation loss, so with the PDK's 5 µm floor the
  radius runs to the bound (R = 5.0 µm, yield 99.05 %). Proposals flag
  parameters that end on a bound; the demo uses cspdk's default 10 µm
  radius as the floor. A radius-dependent loss term, or measured loss per
  radius, would remove that floor.
- Resonance wavelength is not optimised: it varies by more than an FSR
  across a chip (step 7), so it needs tuning or the step 8 spatial model.
- JAX gradients were not needed: a 2-D search converges in seconds.

### 11. Benchmarks, HTML reports, reproducibility ✅

- **Suites** are TOML files in `benchmarks/` (`demo.toml`: synthetic data
  and the CORNERSTONE flow, ~15 s; `acceptance.toml`: all datasets,
  ~90 s with 8 workers). A suite is a seed, a tolerance, an ordered list of
  `photonic-eng` commands with their options, and acceptance targets on
  `<stage>.<metric>` (reusing `Limit`). Each stage states its data's
  provenance, which the report prints.
- `benchmarks/` package: `config.py` (validated suite), `runner.py`,
  `metrics.py` (deterministic metrics per command, comparison, targets),
  `report.py` (one self-contained HTML file, inline SVG charts beside
  tables, light/dark).
- **Run directory** `experiments/benchmarks/<suite>-<UTC time>/`:
  `run.json` (suite, config SHA-256, git SHA/branch/dirty flag, Python,
  platform and package versions, per-stage argv, status, time and the
  SHA-256 of every input file, a fingerprint per dataset over its raw
  spectra's SHA-256s, acceptance results), `metrics.json`, `logs/`,
  `stages/<name>/` (the commands' own outputs) and `report.html`, copied to
  `reports/`.
- Missing inputs or the absent layout extra skip a stage; an input whose
  SHA-256 differs from the suite's fails it. Every stage runs in its own
  process (see finding 1).
- **Reproducibility:** `photonic-eng compare-runs REF RUN` or
  `make benchmark REFERENCE=<run dir>` compares every metric with
  `math.isclose` (rtol 10⁻⁶, atol 10⁻⁹); any difference exits 1. Wall-clock
  times stay out of the metrics.
- `make benchmark-demo`, `make benchmark`; both exit 1 if a stage or a
  target fails.

#### Results (2 Dec 2026, `acceptance.toml`, seed 0)

12 of 14 targets pass; two held-out reductions fall just short of 50 %:

| Target | Value | |
| --- | --- | --- |
| Characterisation success, chip 10 / wafer | 99.7 % / 99.2 % | ✓ |
| Held-out dies (wafer): n_g, loss, Q | −67 %, −58 %, −74 % | ✓ |
| Held-out dies (wafer): self-coupling | −46 % | ✗ |
| Held-out tiles (chip 10): n_g, Q | −87 %, −53 % | ✓ |
| Held-out tiles (chip 10): loss | −49 % | ✗ |
| Held-out dies (synthetic): n_g | −51 % | ✓ |
| Parameter 95 % CIs finite (wafer) | 100 % | ✓ |
| GP 95 % interval coverage, λ_res (wafer) | 0.953 | ✓ |
| Layout and proposed design: check violations | 0 and 0 | ✓ |

Every value matches the step 6–10 results. Two full reruns reproduced all
metrics of all 10 stages with no difference, on the same dataset
fingerprints (chip 10: 371 spectra; wafer: 2074 + 244). A third run on
3 Dec, from the clean commit `26043c7`, again matched every metric; its
report is `docs/reports/acceptance.html`.

Findings:

1. **GDS bytes depended on process history.** In one Python process,
   `design-ring` after `layout-ring` wrote a GDS with a different SHA-256
   (`c3c89b…`) from the same design written alone (`857d1c…`), presumably
   from gdsfactory's process-wide cell state. Stages now run as separate
   processes and reproduce the standalone hashes (`a04a6b…`, `857d1c…`).
   The step 12 tools reuse the same subprocess runner.
2. **The two failing targets are real, not noise**: they are
   deterministic and match earlier runs. Loss on chip 10 is limited by its
   4.1 dB/cm repeatability (step 8), and self-coupling on the wafer by the
   prior-dependent branch. The targets were left at the plan's 50 %.

### 12. AI orchestrator 🔄

- Expose steps 3–11 as typed tool functions; an LLM agent (local Qwen or an
  existing endpoint, configured by environment variables) plans and calls
  them and writes a narrative summary. The tools are usable without the LLM.

Built on 2 Dec 2026 on the step 11 branch. The step stays open until it
has run against a real model, which follows on a separate branch. What is
built:

- **`orchestrator/tools.py`, 10 tools** with pydantic inputs (their JSON
  schema is the LLM's tool definition):
  - `list_datasets`, `list_specs` and `list_suites`;
  - `ingest_ubc`, limited to the two known archives, SHA-256 checked;
  - `run_synthetic_demo`, `analyze_dataset` and `analyze_variability`;
  - `layout_ring` and `design_ring`;
  - `run_benchmark`.
- **How a tool runs:** each command runs as a separate process through
  the benchmark runner's `run_stage`, as step 11 finding 1 requires.
  It returns the step 11 metrics, so the agent and the benchmarks report
  the same numbers.
- **Outputs:** the caller never chooses an output path. Spec and suite
  names must name files in `configs/specs/` and `benchmarks/`.
  Synthetic demos use a registry inside the workspace, so they never mix
  with measurements.
- **Approval gate:** `ingest_ubc`, `analyze_*` and `run_benchmark`
  process measured data, so the operator approves each call. The
  operator answers interactively or passes `--approve-all`. Without a
  terminal, these calls are denied. A denied call is reported back to the
  model as an error, not raised.
- **`orchestrator/llm.py`:** an OpenAI-compatible `chat/completions` client
  on the standard library, so it needs no new dependency. It works with
  vLLM, Ollama, llama.cpp and LM Studio serving Qwen. It is configured by
  `PHOTONIC_LLM_BASE_URL`, `PHOTONIC_LLM_MODEL`, `PHOTONIC_LLM_API_KEY`
  and `PHOTONIC_LLM_TIMEOUT_S`. Errors carry the HTTP status, never the
  URL or the key.
- **`orchestrator/agent.py`:** the agent loop. The system prompt states the
  provenance rules and allows numbers only from tool results. Each run
  writes `transcript.json` (every call, its arguments, result and time)
  and `summary.md`. When the step budget runs out, the agent asks the
  model for a summary without tools.
- **CLI:**
  - `photonic-eng tool [NAME] --args JSON`: lists the tools, or runs one
    without an LLM.
  - `photonic-eng orchestrate "GOAL"`: runs the agent.

Still open:

- **A run against a real model.** Tested so far:
  - a scripted model that drives real tool calls;
  - an HTTP stub that checks the wire format.

  No endpoint was reachable in development.
- **Tool calling on Qwen:** models served without native tool calling
  (some Ollama templates) put the calls in the message text. The client
  does not parse those.

### 13. Application package

- Pitch deck, executive summary, competitive analysis, two videos, and the
  benchmark report link. Customer-interview notes as validation evidence.

## Acceptance criteria (targets, not results)

| Metric | Target | Produced by |
| ------ | ------ | ----------- |
| Real dataset ingested | ≥ 1 | step 7 |
| Device families | 1 (MRR) | steps 1–5 |
| Characterisation success | ≥ 95 % eligible spectra | steps 4, 7, 8 |
| Calibration error reduction | ≥ 50 % vs nominal, held-out | steps 5–6, 8 |
| Statistical evaluation | held-out devices/dies | steps 6, 8 |
| Uncertainty | parameter 95 % CIs | step 5 |
| Reproducibility | same config ⇒ same results within tolerance | step 11 ✅ |
| Layout | ≥ 1 PDK-based GDSII | step 9 |
| Verification | automated regression tests | all steps |

## Schedule

| Period | Steps | Status |
| ------ | ----- | ------ |
| 29 Nov – 6 Dec | 0–7 | ✅ done 2 Dec |
| 7–13 Dec | 8 | ✅ done 2 Dec |
| 14–20 Dec | 9–10 | ✅ done 2 Dec |
| 21–27 Dec | 11 | ✅ done 2 Dec |
| 28 Dec – 2 Jan | 12, 13 draft | ⬜ |
| 3–4 Jan | 13, submission | ⬜ |

Steps 9–10 were done before step 8, on branch
`feature/gds_pdk_design_integration`. Step 8 followed on
`feature/variability`. Step 11 was done on
`feature/benchmarks_and_orchestrator`, which also carries the step 12
tools and agent. The real-model run of step 12 follows on its own branch.