"""Conversion of raw spectra into envelope-normalised linear transmission."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import NDArray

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
