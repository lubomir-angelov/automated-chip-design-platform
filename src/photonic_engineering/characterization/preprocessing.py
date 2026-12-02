"""Conversion of raw spectra into envelope-normalised linear transmission."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import NDArray
from scipy.ndimage import percentile_filter

from photonic_engineering.experimental_registry.models import (
    PowerUnit,
    Spectrum,
)

_MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class NormalizedSpectrum:
    """Linear transmission with the coupler envelope divided out.

    Attributes:
        wavelength_nm: Strictly increasing wavelength grid.
        transmission: Dimensionless linear transmission, about 1 off
            resonance.
        method: Human-readable description of the normalisation applied.
    """

    wavelength_nm: NDArray[np.float64]
    transmission: NDArray[np.float64]
    method: str


def power_db(spectrum: Spectrum) -> NDArray[np.float64]:
    """Returns the detected power on a logarithmic scale (dB or dBm).

    Raises:
        ValueError: Linear power contains non-positive samples.
    """
    if spectrum.power_unit is not PowerUnit.LINEAR:
        return spectrum.power
    if (spectrum.power <= 0).any():
        raise ValueError("Linear power must be positive to convert to dB.")
    return 10 * np.log10(spectrum.power)


def usable_band(
    spectrum: Spectrum, max_drop_db: float, window_nm: float = 3.0
) -> tuple[Spectrum, str]:
    """Keeps the contiguous band where the envelope is within ``max_drop_db``.

    A sweep wider than the grating-coupler passband reaches the detector
    noise floor at its edges. A polynomial envelope cannot follow that
    roll-off, and noise there is detected as resonance dips. The envelope
    is the 90th percentile of the power in dB over ``window_nm``: wider than
    a resonance dip, so dips are ignored, and robust to noise spikes. The
    band runs outwards from the envelope maximum. The raw spectrum is not
    modified.

    Returns:
        The trimmed spectrum (sorted by wavelength) and a description of
        the trimming for the preprocessing record.

    Raises:
        ValueError: ``max_drop_db`` is not positive.
    """
    if max_drop_db <= 0:
        raise ValueError(f"max_drop_db must be positive; got {max_drop_db}.")
    order = np.argsort(spectrum.wavelength_nm, kind="stable")
    wavelength = spectrum.wavelength_nm[order]
    level_db = power_db(spectrum)[order]
    step_nm = float(np.median(np.diff(wavelength)))
    size = max(1, round(window_nm / step_nm))
    envelope = percentile_filter(level_db, 90, size=size, mode="nearest")
    peak = int(np.argmax(envelope))
    outside = envelope < envelope[peak] - max_drop_db
    below = np.flatnonzero(outside[:peak])
    above = np.flatnonzero(outside[peak:])
    start = int(below[-1]) + 1 if below.size else 0
    stop = peak + int(above[0]) if above.size else wavelength.size
    trimmed = Spectrum(
        wavelength[start:stop],
        spectrum.power[order][start:stop],
        spectrum.power_unit,
    )
    description = (
        f"usable band {wavelength[start]:.2f}-{wavelength[stop - 1]:.2f} nm "
        f"(envelope within {max_drop_db:g} dB of its peak)"
    )
    return trimmed, description


def normalize_envelope(
    spectrum: Spectrum,
    degree: int = 3,
    clip_sigma: float = 2.5,
    max_iterations: int = 20,
) -> NormalizedSpectrum:
    """Divides out the slowly varying insertion-loss envelope.

    Fits a polynomial in dB to the upper envelope by iteratively excluding
    samples below the fit (resonance dips), so the result is ~1 off
    resonance. Absolute insertion loss is discarded; resonance shape is kept.

    Args:
        spectrum: Raw spectrum.
        degree: Polynomial degree of the envelope in dB.
        clip_sigma: Samples more than this many robust standard deviations
            below the fit are treated as resonance and excluded.
        max_iterations: Upper bound on fit/exclude rounds.

    Raises:
        ValueError: Duplicate wavelengths, or too few off-resonance samples
            to fit the envelope.
    """
    order = np.argsort(spectrum.wavelength_nm, kind="stable")
    wavelength = spectrum.wavelength_nm[order]
    if (np.diff(wavelength) <= 0).any():
        raise ValueError("Spectrum contains duplicate wavelengths.")
    level_db = power_db(spectrum)[order]

    baseline = np.ones(wavelength.size, dtype=bool)
    for _ in range(max_iterations):
        if baseline.sum() <= degree + 1:
            raise ValueError(
                f"Only {baseline.sum()} baseline samples left; cannot fit a "
                f"degree-{degree} envelope."
            )
        envelope = Polynomial.fit(
            wavelength[baseline], level_db[baseline], degree
        )
        residual = level_db - envelope(wavelength)
        on_baseline = residual[baseline]
        mad = np.median(np.abs(on_baseline - np.median(on_baseline)))
        updated = residual > -clip_sigma * _MAD_TO_SIGMA * mad
        if np.array_equal(updated, baseline):
            break
        baseline = updated

    return NormalizedSpectrum(
        wavelength_nm=wavelength,
        transmission=10 ** ((level_db - envelope(wavelength)) / 10),
        method=(
            f"upper-envelope polynomial in dB, degree={degree}, "
            f"clip_sigma={clip_sigma}"
        ),
    )
