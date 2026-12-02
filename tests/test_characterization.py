from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from photonic_engineering.characterization.ingestion import read_csv_spectrum
from photonic_engineering.characterization.parameter_extraction import (
    ExtractionError,
    extract_resonances,
)
from photonic_engineering.characterization.preprocessing import (
    NormalizedSpectrum,
    normalize_envelope,
)
from photonic_engineering.experimental_registry.models import (
    PowerUnit,
    Spectrum,
)
from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
    all_pass_transmission,
    free_spectral_range_nm,
)
from photonic_engineering.simulation.synthetic_measurement import (
    sample_fabricated_ring,
    synthetic_spectrum_db,
)


def test_csv_ingestion_converts_wavelength_to_nm(tmp_path: Path) -> None:
    path = tmp_path / "sweep.csv"
    path.write_text("wavelength,power\n1.55e-6,-10\n1.551e-6,-11\n")
    spectrum = read_csv_spectrum(
        path,
        wavelength_column="wavelength",
        power_column="power",
        power_unit=PowerUnit.DBM,
        wavelength_unit="m",
    )
    np.testing.assert_allclose(spectrum.wavelength_nm, [1550.0, 1551.0])
    np.testing.assert_array_equal(spectrum.power, [-10.0, -11.0])


def test_csv_ingestion_names_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "sweep.csv"
    path.write_text("wl,p\n1550,-10\n")
    with pytest.raises(ValueError, match="missing column"):
        read_csv_spectrum(
            path,
            wavelength_column="wavelength",
            power_column="p",
            power_unit=PowerUnit.DB,
        )


def test_envelope_normalisation_recovers_bare_ring(
    nominal_ring: RingParameters, wavelength_nm: NDArray[np.float64]
) -> None:
    raw_db = synthetic_spectrum_db(
        wavelength_nm, nominal_ring, np.random.default_rng(0), noise_db=0.0
    )
    normalized = normalize_envelope(
        Spectrum(wavelength_nm, raw_db, PowerUnit.DB)
    )
    ideal = all_pass_transmission(wavelength_nm, nominal_ring)
    assert np.max(np.abs(normalized.transmission / ideal - 1)) < 0.01


def test_normalisation_rejects_duplicate_wavelengths() -> None:
    wavelength = np.array([1550.0, 1550.0, 1551.0])
    with pytest.raises(ValueError, match="duplicate"):
        normalize_envelope(Spectrum(wavelength, np.zeros(3), PowerUnit.DB))


def test_extraction_success_rate_on_synthetic_population(
    nominal_ring: RingParameters, wavelength_nm: NDArray[np.float64]
) -> None:
    rng = np.random.default_rng(42)
    n_devices, successes = 40, 0
    for _ in range(n_devices):
        truth = sample_fabricated_ring(nominal_ring, rng)
        raw_db = synthetic_spectrum_db(wavelength_nm, truth, rng)
        fits = extract_resonances(
            normalize_envelope(Spectrum(wavelength_nm, raw_db, PowerUnit.DB))
        )
        expected = sorted((truth.round_trip_amplitude, truth.self_coupling))
        successes += len(fits) >= 3 and all(
            f.converged
            and np.allclose(
                [f.amplitude_low, f.amplitude_high], expected, atol=5e-4
            )
            for f in fits
        )
    assert successes / n_devices >= 0.95


def test_extraction_requires_two_resonances() -> None:
    flat = NormalizedSpectrum(
        np.linspace(1550, 1551, 100), np.ones(100), method="none"
    )
    with pytest.raises(ExtractionError, match="at least two"):
        extract_resonances(flat)


def test_fsr_is_recovered_across_an_undetected_resonance(
    nominal_ring: RingParameters, wavelength_nm: NDArray[np.float64]
) -> None:
    transmission = all_pass_transmission(wavelength_nm, nominal_ring)
    fsr = free_spectral_range_nm(
        1550, nominal_ring.n_group, nominal_ring.length_um
    )
    dips = extract_resonances(
        NormalizedSpectrum(wavelength_nm, transmission, method="ideal")
    )
    # Blank out one interior resonance, as a too-shallow dip would be.
    hidden = dips[1].wavelength_nm
    transmission[np.abs(wavelength_nm - hidden) < fsr / 4] = 1.0
    fits = extract_resonances(
        NormalizedSpectrum(wavelength_nm, transmission, method="ideal")
    )
    assert len(fits) == len(dips) - 1
    np.testing.assert_allclose([f.fsr_nm for f in fits], fsr, rtol=0.02)


def test_usable_band_drops_the_noise_floor_at_the_sweep_edges() -> None:
    from photonic_engineering.characterization.preprocessing import usable_band

    wavelength = np.arange(1480.0, 1580.0, 0.01)
    rng = np.random.default_rng(0)
    # Coupler passband peaking at 1530 nm, clipped by a -60 dBm noise floor.
    power = np.maximum(-20 - 0.02 * (wavelength - 1530) ** 2, -60)
    power = power + rng.normal(0, 0.3, wavelength.size)
    raw = Spectrum(wavelength, power, PowerUnit.DBM)
    trimmed, description = usable_band(raw, 12.0)
    # -20 - 0.02 d² = -32 at d = ±24.5 nm.
    assert trimmed.wavelength_nm[0] == pytest.approx(1505.5, abs=1.0)
    assert trimmed.wavelength_nm[-1] == pytest.approx(1554.5, abs=1.0)
    assert "within 12 dB" in description
    assert raw.wavelength_nm.size == wavelength.size  # raw is untouched
    with pytest.raises(ValueError, match="positive"):
        usable_band(raw, 0.0)
