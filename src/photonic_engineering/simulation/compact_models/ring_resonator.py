"""Analytic compact model of an all-pass (single-bus) microring resonator.

Conventions: wavelengths in nm, lengths in µm, propagation loss in dB/cm of
optical power. ``a`` is the round-trip field amplitude transmission and ``t``
the coupler self-coupling field amplitude, both in [0, 1].
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

_NM_PER_UM = 1e3
_CM_PER_UM = 1e-4


@dataclass(frozen=True)
class RingParameters:
    """Physical parameters of an all-pass ring.

    Attributes:
        length_um: Round-trip length, e.g. ``2 * pi * radius_um``.
        n_eff: Effective index at ``center_wavelength_nm``.
        n_group: Group index, assumed constant over the band.
        loss_db_per_cm: Propagation power loss.
        self_coupling: Coupler self-coupling field amplitude ``t``.
        center_wavelength_nm: Reference wavelength for ``n_eff``.
    """

    length_um: float
    n_eff: float
    n_group: float
    loss_db_per_cm: float
    self_coupling: float
    center_wavelength_nm: float = 1550.0

    @property
    def round_trip_amplitude(self) -> float:
        """Round-trip field amplitude ``a`` implied by the propagation loss."""
        return amplitude_from_loss(self.loss_db_per_cm, self.length_um)


def amplitude_from_loss(loss_db_per_cm: float, length_um: float) -> float:
    """Converts power loss in dB/cm to a round-trip field amplitude."""
    return float(10 ** (-loss_db_per_cm * length_um * _CM_PER_UM / 20))


def loss_from_amplitude(amplitude: float, length_um: float) -> float:
    """Converts a round-trip field amplitude to power loss in dB/cm."""
    return float(-20 * np.log10(amplitude) / (length_um * _CM_PER_UM))


def effective_index(
    wavelength_nm: ArrayLike, params: RingParameters
) -> NDArray[np.float64]:
    """First-order dispersive effective index, consistent with ``n_group``.

    Uses ``n_g = n_eff - λ dn_eff/dλ`` linearised at the center wavelength.
    """
    wl = np.asarray(wavelength_nm, dtype=np.float64)
    lam0 = params.center_wavelength_nm
    return params.n_eff - (params.n_group - params.n_eff) * (wl - lam0) / lam0


def round_trip_phase(
    wavelength_nm: ArrayLike, params: RingParameters
) -> NDArray[np.float64]:
    """Round-trip optical phase ``φ = 2π n_eff(λ) L / λ`` in radians."""
    wl = np.asarray(wavelength_nm, dtype=np.float64)
    length_nm = params.length_um * _NM_PER_UM
    return 2 * np.pi * effective_index(wl, params) * length_nm / wl


def all_pass_transmission_from_phase(
    phase: ArrayLike, amplitude: float, self_coupling: float
) -> NDArray[np.float64]:
    """Through-port power transmission as a function of round-trip phase.

    This is the expanded form of ``|(t - a e^{-iφ}) / (1 - t a e^{-iφ})|²``.
    """
    a, t = amplitude, self_coupling
    cos_phi = np.cos(np.asarray(phase, dtype=np.float64))
    numerator = a**2 - 2 * a * t * cos_phi + t**2
    denominator = 1 - 2 * a * t * cos_phi + (a * t) ** 2
    return numerator / denominator


def all_pass_transmission(
    wavelength_nm: ArrayLike, params: RingParameters
) -> NDArray[np.float64]:
    """Linear through-port power transmission over a wavelength grid."""
    return all_pass_transmission_from_phase(
        round_trip_phase(wavelength_nm, params),
        params.round_trip_amplitude,
        params.self_coupling,
    )


def free_spectral_range_nm(
    wavelength_nm: float, n_group: float, length_um: float
) -> float:
    """Free spectral range ``λ² / (n_g L)`` near ``wavelength_nm``."""
    return wavelength_nm**2 / (n_group * length_um * _NM_PER_UM)


def loaded_q(
    wavelength_nm: float, fsr_nm: float, amplitude: float, self_coupling: float
) -> float:
    """Loaded quality factor ``λ / FWHM`` of an all-pass resonance."""
    at = amplitude * self_coupling
    return float(np.pi * np.sqrt(at) * wavelength_nm / (fsr_nm * (1 - at)))


def extinction_ratio_db(amplitude: float, self_coupling: float) -> float:
    """Ratio of off- to on-resonance transmission, in dB.

    Infinite at critical coupling (``a == t``).
    """
    a, t = amplitude, self_coupling
    t_max = (a + t) ** 2 / (1 + a * t) ** 2
    t_min = (a - t) ** 2 / (1 - a * t) ** 2
    if t_min == 0:
        return float("inf")
    return float(10 * np.log10(t_max / t_min))
