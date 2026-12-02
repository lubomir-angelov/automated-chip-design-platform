PYTHON ?= .venv/bin/python

.DEFAULT_GOAL := check
.PHONY: install install-layout lint format typecheck test check demo ubc-data ubc-analysis layout-demo design-demo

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

ubc-analysis: ubc-data  ## Ingest the chip and analyse it with 2 mm spatial hold-out tiles
	$(PYTHON) -m photonic_engineering.cli ingest-ubc $(UBC_DIR)/$(UBC_CHIP).zip --registry experiments/ubc_registry
	$(PYTHON) -m photonic_engineering.cli analyze --registry experiments/ubc_registry \
		--dataset ubc-sip-variability/$(UBC_CHIP) --output experiments/ubc_analysis \
		--tile-mm 2 --dispersion --spec configs/specs/mrr_filter_example.json

layout-demo:  ## CORNERSTONE Si220 ring GDS + manifest (needs install-layout)
	$(PYTHON) -m photonic_engineering.cli layout-ring --radius-um 10 --gap-um 0.27 \
		--output experiments/layout

# The 10 um floor is cspdk's default strip radius: the model has no bend
# radiation loss, so it would otherwise favour the 5 um PDK minimum.
design-demo:  ## Max-yield ring for a spec, with its layout (needs install-layout)
	$(PYTHON) -m photonic_engineering.cli design-ring \
		--spec configs/specs/cornerstone_ring_design.json --min-radius-um 10 \
		--output experiments/design
