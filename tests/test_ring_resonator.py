from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.signal import find_peaks

from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
    all_pass_transmission,
    amplitude_from_loss,
    effective_index,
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


def test_from_design_ignores_geometry_and_names_missing_keys(
    nominal_ring: RingParameters,
) -> None:
    design = {
        "radius_um": 10.0,
        "length_um": nominal_ring.length_um,
        "n_eff": 2.44,
        "n_group": 4.2,
        "loss_db_per_cm": 3.0,
        "self_coupling": 0.995,
    }
    assert RingParameters.from_design(design) == nominal_ring
    with pytest.raises(KeyError, match="n_group"):
        RingParameters.from_design({"length_um": 1.0, "n_eff": 2.4})


def test_dispersive_index_reproduces_group_index_and_its_slope(
    nominal_ring: RingParameters,
) -> None:
    params = replace(nominal_ring, group_index_slope_per_nm=1.5e-4)
    step = 1e-3
    wl = 1550 + np.array([-2, -1, 0, 1, 2]) * step
    n = effective_index(wl, params)
    n_group = n - wl * np.gradient(n, step)
    assert np.isclose(n_group[2], params.n_group, atol=1e-9)
    assert np.isclose(np.gradient(n_group, step)[2], 1.5e-4, rtol=1e-3)


def test_self_coupling_dispersion_is_clipped_to_physical_range(
    nominal_ring: RingParameters,
) -> None:
    params = replace(nominal_ring, self_coupling_slope_per_nm=1e-3)
    t = params.self_coupling_at(np.array([1450.0, 1550.0, 1650.0]))
    np.testing.assert_allclose(t, [0.895, 0.995, 1.0])
