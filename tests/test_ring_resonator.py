import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
    all_pass_transmission,
    amplitude_from_loss,
    extinction_ratio_db,
    free_spectral_range_nm,
    loaded_q,
    loss_from_amplitude,
    round_trip_phase,
)


def test_closed_form_matches_complex_field_expression(
    nominal_ring: RingParameters, wavelength_nm: NDArray[np.float64]
) -> None:
    a, t = nominal_ring.round_trip_amplitude, nominal_ring.self_coupling
    field = np.exp(-1j * round_trip_phase(wavelength_nm, nominal_ring))
    expected = np.abs((t - a * field) / (1 - t * a * field)) ** 2
    np.testing.assert_allclose(
        all_pass_transmission(wavelength_nm, nominal_ring), expected
    )


def test_loss_amplitude_round_trip() -> None:
    amplitude = amplitude_from_loss(3.0, 62.8)
    assert 0 < amplitude < 1
    assert np.isclose(loss_from_amplitude(amplitude, 62.8), 3.0)


def test_sampled_spectrum_matches_analytic_fsr_q_and_er(
    nominal_ring: RingParameters,
) -> None:
    wavelength = np.arange(1540.0, 1560.0, 1e-4)
    transmission = all_pass_transmission(wavelength, nominal_ring)
    dips, _ = find_peaks(-transmission)
    resonance = wavelength[dips]
    center = resonance[np.argmin(np.abs(resonance - 1550))]

    fsr = free_spectral_range_nm(center, 4.2, nominal_ring.length_um)
    assert np.isclose(np.diff(resonance).mean(), fsr, rtol=5e-3)

    a, t = nominal_ring.round_trip_amplitude, nominal_ring.self_coupling
    near = np.abs(wavelength - center) < fsr / 2
    t_min, t_max = transmission[near].min(), transmission[near].max()
    measured_er = 10 * np.log10(t_max / t_min)
    assert np.isclose(measured_er, extinction_ratio_db(a, t), atol=0.01)

    half_depth = transmission[near] < (t_min + t_max) / 2
    fwhm = half_depth.sum() * 1e-4
    assert np.isclose(center / fwhm, loaded_q(center, fsr, a, t), rtol=0.02)


def test_extinction_is_infinite_at_critical_coupling() -> None:
    assert extinction_ratio_db(0.99, 0.99) == float("inf")
