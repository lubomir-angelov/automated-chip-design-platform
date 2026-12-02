from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from photonic_engineering.characterization.parameter_extraction import (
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
from photonic_engineering.optimization.calibration import (
    PARAMETER_NAMES,
    CalibrationError,
    calibrate_ring,
)
from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
    all_pass_transmission,
)
from photonic_engineering.simulation.synthetic_measurement import (
    synthetic_spectrum_db,
)


@pytest.fixture
def fabricated(nominal_ring: RingParameters) -> RingParameters:
    return replace(
        nominal_ring,
        n_eff=2.4465,
        n_group=4.23,
        loss_db_per_cm=4.0,
        self_coupling=0.993,
    )


def _measure(
    truth: RingParameters, wavelength_nm: NDArray[np.float64], seed: int
) -> NormalizedSpectrum:
    raw_db = synthetic_spectrum_db(
        wavelength_nm, truth, np.random.default_rng(seed)
    )
    return normalize_envelope(Spectrum(wavelength_nm, raw_db, PowerUnit.DB))


def test_calibration_recovers_truth_within_confidence_interval(
    nominal_ring: RingParameters,
    fabricated: RingParameters,
    wavelength_nm: NDArray[np.float64],
) -> None:
    spectrum = _measure(fabricated, wavelength_nm, seed=1)
    result = calibrate_ring(
        spectrum, extract_resonances(spectrum), nominal_ring
    )

    assert result.converged and not result.at_bound
    assert set(result.bounds) == set(PARAMETER_NAMES)
    for name in PARAMETER_NAMES:
        low, high = result.confidence_95[name]
        assert low <= getattr(fabricated, name) <= high, name
    assert result.error_reduction >= 0.5


def test_mirror_solution_has_identical_spectrum(
    nominal_ring: RingParameters,
    fabricated: RingParameters,
    wavelength_nm: NDArray[np.float64],
) -> None:
    spectrum = _measure(fabricated, wavelength_nm, seed=2)
    result = calibrate_ring(
        spectrum, extract_resonances(spectrum), nominal_ring
    )
    np.testing.assert_allclose(
        all_pass_transmission(wavelength_nm, result.mirror),
        all_pass_transmission(wavelength_nm, result.parameters),
        atol=1e-12,
    )
    fitted, mirror = result.parameters, result.mirror
    assert np.isclose(mirror.self_coupling, fitted.round_trip_amplitude)
    assert np.isclose(mirror.round_trip_amplitude, fitted.self_coupling)


def test_inconsistent_nominal_length_is_rejected(
    nominal_ring: RingParameters,
    fabricated: RingParameters,
    wavelength_nm: NDArray[np.float64],
) -> None:
    spectrum = _measure(fabricated, wavelength_nm, seed=3)
    wrong_length = replace(nominal_ring, length_um=nominal_ring.length_um * 2)
    with pytest.raises(CalibrationError, match="consecutive"):
        calibrate_ring(spectrum, extract_resonances(spectrum), wrong_length)
