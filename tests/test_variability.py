"""Variability analysis on synthetic devices with known geometry.

The synthetic racetracks use the UBC design and the OE 2017 sensitivities,
so the expected Δw, Δh, die offsets and spreads are known exactly.
"""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photonic_engineering import pipeline
from photonic_engineering.characterization import ubc_sip_variability
from photonic_engineering.cli import main
from photonic_engineering.experimental_registry.models import (
    DeviceIdentity,
    MeasurementMetadata,
    PowerUnit,
    ProcessProvenance,
    Spectrum,
)
from photonic_engineering.experimental_registry.registry import (
    MeasurementRegistry,
)
from photonic_engineering.optimization import variability as var
from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
    effective_index,
)
from photonic_engineering.simulation.synthetic_measurement import (
    synthetic_spectrum_db,
)
from photonic_engineering.verification.specification import DeviceSpec, Limit

REF = var.OE2017_RACETRACK
DESIGN = ubc_sip_variability.DESIGN
# Every device shares Δh = −2 nm, which moves the width-corrected
# wavelength λ′ by ≈ −3.5 nm: past FSR/2 (≈ 3.35 nm) from the nominal
# reference. Assigning modes by distance to nominal would split them.
DELTA_HEIGHT_NM = -2.0


def _ring(delta_width_nm: float, delta_height_nm: float) -> RingParameters:
    """A device whose reference mode sits where the sensitivities put it."""
    nominal = RingParameters.from_design(DESIGN)
    n_group = (
        REF.n_group
        + REF.dng_dw * delta_width_nm
        + (REF.dng_dh * delta_height_nm)
    )
    target = (
        REF.wavelength_nm
        + REF.dlambda_dw * delta_width_nm
        + (REF.dlambda_dh * delta_height_nm)
    )
    # Loss and coupling near the IME wafer's medians (≈ 21 dB/cm, t ≈ 0.96):
    # ≈ 9 dB dips. The design's 3 dB/cm prior would give 1.3 dB dips.
    ring = replace(
        nominal, n_group=n_group, loss_db_per_cm=20.0, self_coupling=0.96
    )
    # Shift n_eff so that a resonance (integer phase / 2π) falls at target.
    length_nm = ring.length_um * 1e3
    cycles = float(effective_index(target, ring)) * length_nm / target
    x = (target - ring.center_wavelength_nm) / ring.center_wavelength_nm
    shift = (round(cycles) - cycles) * target / (length_nm * (1 + x))
    return replace(ring, n_eff=ring.n_eff + shift)


def _register(
    registry: MeasurementRegistry,
    dataset: str,
    truth: pd.DataFrame,
    seed: int,
    die_shift_nm: dict[str, float] | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    wavelength_nm = np.arange(1500.0, 1590.0, 0.01)
    for row in truth.to_dict("records"):
        ring = _ring(float(row["dw"]), float(row["dh"]))
        shift = (die_shift_nm or {}).get(str(row["die"]), 0.0)
        if shift:  # e.g. stage temperature: all resonances move together
            ring = replace(
                ring,
                n_eff=ring.n_eff + shift * ring.n_group / REF.wavelength_nm,
            )
        registry.register(
            Spectrum(
                wavelength_nm,
                synthetic_spectrum_db(wavelength_nm, ring, rng, noise_db=0.02),
                PowerUnit.DB,
            ),
            MeasurementMetadata(
                dataset=dataset,
                process=ProcessProvenance(
                    foundry="synthetic", platform="SOI 220 nm", synthetic=True
                ),
                device=DeviceIdentity(
                    wafer="W",
                    die=str(row["die"]),
                    device=str(row["device"]),
                    x_um=float(row["x"]),
                    y_um=float(row["y"]),
                ),
                nominal_design=DESIGN,
            ),
        )


@pytest.fixture(scope="module")
def truth() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for die, die_dw in (("D0", 4.0), ("D1", 10.0)):
        for k in range(12):
            rows.append(
                {
                    "die": die,
                    "device": f"r{k:02d}",
                    "x": 500.0 * k,
                    "y": 3000.0 * (k % 2),
                    "dw": die_dw + rng.normal(0, 1.0),
                    "dh": DELTA_HEIGHT_NM + rng.normal(0, 0.3),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def registry(
    truth: pd.DataFrame, tmp_path_factory: pytest.TempPathFactory
) -> MeasurementRegistry:
    registry = MeasurementRegistry(tmp_path_factory.mktemp("var") / "reg")
    _register(registry, "run1", truth, seed=1)
    _register(registry, "run2", truth, seed=2, die_shift_nm={"D1": 0.05})
    return registry


def test_geometry_inverts_the_sensitivity_matrix() -> None:
    dw, dh = 5.0, -2.0
    dng = REF.dng_dw * dw + REF.dng_dh * dh
    dlam = REF.dlambda_dw * dw + REF.dlambda_dh * dh
    got_w, got_h = REF.geometry(np.array([dng]), np.array([dlam]))
    assert got_w[0] == pytest.approx(dw) and got_h[0] == pytest.approx(dh)


def test_reference_is_refused_for_another_design() -> None:
    assert var.reference_for(DESIGN) is REF
    with pytest.raises(ValueError, match="radius_um"):
        var.reference_for({**DESIGN, "radius_um": 10.0})


def test_modes_and_geometry_are_recovered_across_the_window_edge(
    registry: MeasurementRegistry, truth: pd.DataFrame
) -> None:
    analyses = pipeline.analyze_dataset(registry, "run1", fit_dispersion=True)
    frame, centre = var.mode_frame(analyses, REF)
    assert len(frame) == len(truth)
    assert centre == pytest.approx(
        REF.wavelength_nm + 1.75 * DELTA_HEIGHT_NM, abs=0.6
    )
    merged = frame.merge(truth, on=["die", "device"])
    assert np.abs(merged["delta_width_nm"] - merged["dw"]).max() < 1.0
    assert np.abs(merged["delta_height_nm"] - merged["dh"]).max() < 0.5
    assert merged["in_validity_range"].all()

    components = var.variance_components(frame, "delta_width_nm")
    assert components["between_sigma"] > 3 * components["within_sigma"]


def test_repeatability_separates_die_drift_from_noise(
    registry: MeasurementRegistry,
) -> None:
    first = pipeline.analyze_dataset(registry, "run1", fit_dispersion=True)
    second = pipeline.analyze_dataset(registry, "run2", fit_dispersion=True)
    result = var.repeatability(first, second)
    assert result["n_devices"] == 24
    offsets = result["die_offset_nm"]
    assert isinstance(offsets, dict)
    assert offsets["D1"] == pytest.approx(-0.05, abs=0.01)
    assert abs(offsets["D0"]) < 0.01
    sigma = result["sigma"]
    assert isinstance(sigma, dict) and sigma["lambda_res_nm"] < 0.01


def _gp_field(seed: int) -> pd.DataFrame:
    """Two dies of a known exponential-kernel field plus nugget."""
    rng = np.random.default_rng(seed)
    kernel = var.KernelHyperparameters(1.5, 3000.0, 0.3)
    rows = []
    for die in ("A", "B"):
        xy = rng.uniform(0, 8000, size=(150, 2))
        cov = kernel.covariance(xy, xy) + 0.3**2 * np.eye(len(xy))
        values = 5.0 * (die == "B") + rng.multivariate_normal(
            np.zeros(len(xy)), cov
        )
        rows += [
            {"wafer": "W", "die": die, "device": f"{die}{i}", "x_um": x,
             "y_um": y, "lambda_res_nm": v, "linewidth_nm": 0.1}
            for i, ((x, y), v) in enumerate(zip(xy, values, strict=True))
        ]  # fmt: skip
    return pd.DataFrame(rows)


def test_gp_beats_die_mean_with_calibrated_intervals() -> None:
    result = var.spatial_holdout(_gp_field(3), "lambda_res_nm", 2.0, 0.3, 0)
    assert result.gp_error < 0.8 * result.die_mean_error
    assert result.die_mean_error < result.global_mean_error
    assert 0.85 <= result.gp_coverage_95 <= 1.0
    assert 1000 < result.kernel.length_um < 9000
    assert result.kernel.noise_sigma == pytest.approx(0.3, abs=0.15)


def test_monte_carlo_yield_matches_its_training_population() -> None:
    rng = np.random.default_rng(5)
    n = 400
    frame = pd.DataFrame(
        {
            "die": [f"D{i % 8}" for i in range(n)],
            "n_group_at_center": rng.normal(4.19, 0.005, n),
            "loss_db_per_cm": np.exp(rng.normal(math.log(10.0), 0.3, n)),
            "self_coupling": rng.normal(0.96, 0.006, n),
        }
    )
    spec = DeviceSpec(
        name="t",
        limits=[
            Limit(quantity="loaded_q", minimum=11000),
            Limit(quantity="extinction_ratio_db", minimum=8.0),
        ],
    )
    reference = RingParameters.from_design(DESIGN)
    result = var.monte_carlo_yield(frame, reference, spec, 0.25, 0, 4000)
    assert 0.05 < result.predicted_yield < 0.95  # a non-trivial test
    assert abs(result.predicted_yield - result.train_observed_yield) < 0.06
    assert abs(result.predicted_yield - result.observed_yield) < max(
        3 * result.observed_std_error, 0.08
    )
    with pytest.raises(ValueError, match="resonance_nm"):
        var.monte_carlo_yield(
            frame,
            reference,
            DeviceSpec(
                name="x", limits=[Limit(quantity="resonance_nm", minimum=1)]
            ),
            0.25,
            0,
        )


def test_cli_writes_modes_and_report(
    registry: MeasurementRegistry, tmp_path: Path
) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text(
        DeviceSpec(
            name="q", limits=[Limit(quantity="loaded_q", minimum=1000)]
        ).model_dump_json()
    )
    out = tmp_path / "out"
    main(
        [
            "variability",
            "--registry", str(registry.root),
            "--dataset", "run1",
            "--repeat-dataset", "run2",
            "--output", str(out),
            "--spec", str(spec),
            "--test-fraction", "0.5",
        ]
    )  # fmt: skip
    report = json.loads((out / "variability.json").read_text())
    assert report["devices"]["assigned"] == 24
    assert set(report["spatial_holdout"]) >= {"lambda_res_nm", "n_group"}
    assert "yield_check" in report and "repeatability" in report
    assert len(pd.read_parquet(out / "modes.parquet")) == 24
