"""Per-resonance parameter extraction from normalised ring spectra.

Each dip is fitted with the exact all-pass ring line shape, parametrised by
``p = a·t`` and ``r = |a − t| / (1 − a·t)`` (the on-resonance field
transmission). An intensity spectrum determines ``a`` and ``t`` only as an
unordered pair: under-coupling (``t > a``) and over-coupling (``t < a``)
produce identical spectra. The fit therefore reports ``amplitude_low`` and
``amplitude_high`` and leaves the branch choice to a caller with priors.
"""

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.signal import find_peaks, peak_widths

from photonic_engineering.characterization.preprocessing import (
    NormalizedSpectrum,
)
from photonic_engineering.fitting import hit_bound, parameter_covariance
from photonic_engineering.simulation.compact_models.ring_resonator import (
    all_pass_transmission_from_phase,
    extinction_ratio_db,
    loaded_q,
)

logger = logging.getLogger(__name__)

_FIT_HALF_WINDOW_FSR = 0.25
_AMPLITUDE_EPS = 1e-9


class ExtractionError(ValueError):
    """Raised when a spectrum has too few resonances to characterise."""


@dataclass(frozen=True)
class ResonanceFit:
    """Fitted properties of one resonance.

    ``{a, t} == {amplitude_low, amplitude_high}``; which is which is not
    identifiable from an intensity spectrum (see module docstring).
    """

    wavelength_nm: float
    wavelength_stderr_nm: float
    fsr_nm: float
    loaded_q: float
    extinction_ratio_db: float
    amplitude_low: float
    amplitude_high: float
    rms_residual: float
    converged: bool
    at_bound: bool


def extract_resonances(
    spectrum: NormalizedSpectrum, min_extinction_db: float = 3.0
) -> list[ResonanceFit]:
    """Finds and fits every resonance deeper than ``min_extinction_db``.

    Resonances whose fit window would leave the measured band are skipped.

    Raises:
        ExtractionError: Fewer than two resonances are found, so the free
            spectral range cannot be measured.
    """
    wavelength, transmission = spectrum.wavelength_nm, spectrum.transmission
    depth = 1 - transmission
    min_prominence = 1 - 10 ** (-min_extinction_db / 10)
    peaks, _ = find_peaks(depth, prominence=min_prominence)
    if peaks.size < 2:
        raise ExtractionError(
            f"Found {peaks.size} resonance(s) deeper than "
            f"{min_extinction_db} dB; at least two are needed for the FSR."
        )

    _, _, left, right = peak_widths(depth, peaks, rel_height=0.5)
    sample_index = np.arange(wavelength.size)
    fwhm_nm = np.interp(right, sample_index, wavelength) - np.interp(
        left, sample_index, wavelength
    )
    peak_wavelengths = wavelength[peaks]
    fsr_nm = np.gradient(peak_wavelengths)

    fits = []
    for center, fsr, fwhm in zip(
        peak_wavelengths, fsr_nm, fwhm_nm, strict=True
    ):
        half_window = _FIT_HALF_WINDOW_FSR * fsr
        if not (
            wavelength[0] <= center - half_window
            and center + half_window <= wavelength[-1]
        ):
            continue
        window = np.abs(wavelength - center) <= half_window
        fits.append(
            _fit_resonance(
                wavelength[window], transmission[window], center, fsr, fwhm
            )
        )
    logger.debug("Fitted %d of %d resonances", len(fits), peaks.size)
    return fits


def _line_shape(
    wavelength_nm: NDArray[np.float64],
    center_nm: float,
    fsr_nm: float,
    product: float,
    on_resonance: float,
) -> NDArray[np.float64]:
    low, high = _amplitudes(product, on_resonance)
    # Linearised round-trip phase about the resonance; cos(φ) is even, so
    # the sign convention does not matter.
    phase = 2 * np.pi * (wavelength_nm - center_nm) / fsr_nm
    return all_pass_transmission_from_phase(phase, low, high)


def _amplitudes(product: float, on_resonance: float) -> tuple[float, float]:
    """Solves ``a·t = product`` and ``|a − t| = r(1 − a·t)`` for (low, high)."""
    difference = on_resonance * (1 - product)
    low = (-difference + np.sqrt(difference**2 + 4 * product)) / 2
    return float(low), float(low + difference)


def _fit_resonance(
    wavelength: NDArray[np.float64],
    transmission: NDArray[np.float64],
    center_nm: float,
    fsr_nm: float,
    fwhm_nm: float,
) -> ResonanceFit:
    # Initial guess from the dip: FWHM = FSR (1 − p) / (π √p) solved for √p.
    finesse_term = np.pi * fwhm_nm / fsr_nm
    product_0 = ((-finesse_term + np.sqrt(finesse_term**2 + 4)) / 2) ** 2
    on_resonance_0 = np.sqrt(max(float(np.min(transmission)), 0.0))
    eps = _AMPLITUDE_EPS
    lower = [wavelength[0], eps, 0.0, 0.5]
    upper = [wavelength[-1], 1 - eps, 1 - eps, 1.5]
    x0 = np.clip(
        [center_nm, product_0, on_resonance_0, 1.0],
        np.add(lower, eps),
        np.subtract(upper, eps),
    )

    def residual(x: NDArray[np.float64]) -> NDArray[np.float64]:
        center, product, on_resonance, scale = map(float, x)
        model = _line_shape(wavelength, center, fsr_nm, product, on_resonance)
        return scale * model - transmission

    result = least_squares(residual, x0, bounds=(lower, upper), x_scale="jac")
    center, product, on_resonance, _ = result.x
    low, high = _amplitudes(product, on_resonance)
    stderr = np.sqrt(np.diag(parameter_covariance(result)))
    return ResonanceFit(
        wavelength_nm=float(center),
        wavelength_stderr_nm=float(stderr[0]),
        fsr_nm=float(fsr_nm),
        loaded_q=loaded_q(center, fsr_nm, low, high),
        extinction_ratio_db=extinction_ratio_db(low, high),
        amplitude_low=low,
        amplitude_high=high,
        rms_residual=float(np.sqrt(np.mean(result.fun**2))),
        converged=bool(result.success),
        at_bound=hit_bound(result),
    )
