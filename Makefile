PYTHON ?= .venv/bin/python

.DEFAULT_GOAL := check
.PHONY: install install-layout lint format typecheck test check demo ubc-data ubc-wafer-data ubc-analysis ubc-wafer-analysis layout-demo design-demo benchmark-demo benchmark

install:  ## Create .venv with pinned dependencies and the package
	uv venv --allow-existing .venv
	uv pip install --python $(PYTHON) -r requirements.txt -e .

install-layout:  ## Same, plus the CORNERSTONE PDK / GDS stack (~200 packages)
	uv venv --allow-existing .venv
	uv pip install --python $(PYTHON) -r requirements-layout.txt -e .

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .

typecheck:
	$(PYTHON) -m mypy

test:
	$(PYTHON) -m pytest

check: lint typecheck test

demo:  ## Synthetic multi-die analysis; writes under experiments/
	$(PYTHON) -m photonic_engineering.cli demo --registry experiments/demo_registry \
		--output experiments/demo_analysis --spec configs/specs/mrr_filter_example.json

# UBC SiP-variability, OFC 2014 chip 10 (371 rings, MIT licence, 68 MB, Git LFS).
UBC_DIR := datasets/raw/ubc_sip_variability
UBC_CHIP := A1-waferS3-1-chip10_1st_run_TE_in_2_out_1_3
UBC_SHA256 := fea99e2229aeb8098e0c83c9f65bcdcc442732cb18fe3dcfb972cc73eea133da
UBC_URL := https://media.githubusercontent.com/media/lukasc-ubc/SiP-variability/master/datasets

ubc-data: $(UBC_DIR)/$(UBC_CHIP).zip  ## Download and verify the chip archive

$(UBC_DIR)/$(UBC_CHIP).zip:
	mkdir -p $(UBC_DIR)
	curl --fail --location --silent --show-error --output $@.part "$(UBC_URL)/$(UBC_CHIP).zip"
	echo "$(UBC_SHA256)  $@.part" | sha256sum --check --quiet
	mv $@.part $@

# OE 2017 wafer: 2074 racetracks on 34 dies (MIT licence, 489 MB, Git LFS).
UBC_WAFER := IME_A4_2015_02
UBC_WAFER_SHA256 := 6a62e12e804f13de28a0c2f504242f2376b91cb838bf1855d8ae2768f3c0de47

ubc-wafer-data: $(UBC_DIR)/$(UBC_WAFER).zip  ## Download and verify the wafer archive

$(UBC_DIR)/$(UBC_WAFER).zip:
	mkdir -p $(UBC_DIR)
	curl --fail --location --silent --show-error --output $@.part "$(UBC_URL)/$(UBC_WAFER).zip"
	echo "$(UBC_WAFER_SHA256)  $@.part" | sha256sum --check --quiet
	mv $@.part $@

# Processes for per-device analysis; results do not depend on it.
WORKERS ?= 8
# Sweeps reach the noise floor at their edges: analyse only the band where
# the coupler envelope is within 12 dB of its peak (10-15 dB is a plateau).
UBC_BAND := --usable-band-db 12 --workers $(WORKERS)
UBC_WAFER_DS := ubc-sip-variability/$(UBC_WAFER)

ubc-analysis: ubc-data  ## Ingest the chip; analyse it and its variability on 2 mm tiles
	$(PYTHON) -m photonic_engineering.cli ingest-ubc $(UBC_DIR)/$(UBC_CHIP).zip --registry experiments/ubc_registry
	$(PYTHON) -m photonic_engineering.cli analyze --registry experiments/ubc_registry \
		--dataset ubc-sip-variability/$(UBC_CHIP) --output experiments/ubc_analysis \
		--tile-mm 2 --dispersion --spec configs/specs/mrr_filter_example.json $(UBC_BAND)
	$(PYTHON) -m photonic_engineering.cli variability --registry experiments/ubc_registry \
		--dataset ubc-sip-variability/$(UBC_CHIP) --output experiments/ubc_variability $(UBC_BAND)

ubc-wafer-analysis: ubc-wafer-data  ## Ingest both wafer runs; held-out dies, variability, yield
	$(PYTHON) -m photonic_engineering.cli ingest-ubc $(UBC_DIR)/$(UBC_WAFER).zip --registry experiments/ubc_registry
	$(PYTHON) -m photonic_engineering.cli ingest-ubc $(UBC_DIR)/$(UBC_WAFER).zip --second-run \
		--registry experiments/ubc_registry
	$(PYTHON) -m photonic_engineering.cli analyze --registry experiments/ubc_registry \
		--dataset $(UBC_WAFER_DS)/run1 --output experiments/ubc_wafer_analysis \
		--dispersion --spec configs/specs/ubc_racetrack_check.json $(UBC_BAND)
	$(PYTHON) -m photonic_engineering.cli variability --registry experiments/ubc_registry \
		--dataset $(UBC_WAFER_DS)/run1 --repeat-dataset $(UBC_WAFER_DS)/run2 \
		--spec configs/specs/ubc_racetrack_check.json \
		--output experiments/ubc_wafer_variability $(UBC_BAND)

layout-demo:  ## CORNERSTONE Si220 ring GDS + manifest (needs install-layout)
	$(PYTHON) -m photonic_engineering.cli layout-ring --radius-um 10 --gap-um 0.27 \
		--output experiments/layout

# The 10 um floor is cspdk's default strip radius: the model has no bend
# radiation loss, so it would otherwise favour the 5 um PDK minimum.
design-demo:  ## Max-yield ring for a spec, with its layout (needs install-layout)
	$(PYTHON) -m photonic_engineering.cli design-ring \
		--spec configs/specs/cornerstone_ring_design.json --min-radius-um 10 \
		--output experiments/design

# Benchmark suites (benchmarks/*.toml): each run gets its own directory under
# experiments/benchmarks/ (config, git SHA, dataset hashes, metrics, logs) and
# an HTML report in reports/. Pass REFERENCE=<earlier run dir> to check that
# the run reproduces it; any difference fails the target.
REFERENCE ?=
BENCH_REF := $(if $(REFERENCE),--reference $(REFERENCE))

benchmark-demo:  ## Synthetic data + CORNERSTONE design flow (~1 min)
	$(PYTHON) -m photonic_engineering.cli benchmark benchmarks/demo.toml $(BENCH_REF)

benchmark: ubc-data ubc-wafer-data  ## Acceptance criteria on all datasets (minutes)
	$(PYTHON) -m photonic_engineering.cli benchmark benchmarks/acceptance.toml $(BENCH_REF)
