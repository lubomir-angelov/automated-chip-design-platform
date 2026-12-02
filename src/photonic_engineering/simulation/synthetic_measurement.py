"""Synthetic ring transmission measurements for tests and demonstrations.

Synthetic spectra are labelled as such in their provenance and must never be
reported as measured results.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
    all_pass_transmission,
)


def coupler_envelope(
    wavelength_nm: NDArray[np.float64],
    peak_wavelength_nm: float = 1550.0,
    bandwidth_3db_nm: float = 40.0,
    peak_insertion_loss_db: float = 6.0,
) -> NDArray[np.float64]:
    """Grating-coupler-like insertion loss envelope in dB (Gaussian in dB).

    Args:
        wavelength_nm: Wavelength grid.
        peak_wavelength_nm: Wavelength of minimum insertion loss.
        bandwidth_3db_nm: Full width at which the loss is 3 dB above peak.
        peak_insertion_loss_db: Fibre-to-fibre loss at the peak, positive.

    Returns:
        Envelope in dB (negative values are loss).
    """
    half_width = bandwidth_3db_nm / 2
    detuning = (wavelength_nm - peak_wavelength_nm) / half_width
    return -peak_insertion_loss_db - 3.0 * detuning**2


def synthetic_spectrum_db(
    wavelength_nm: Sequence[float] | NDArray[np.float64],
    params: RingParameters,
    rng: np.random.Generator,
    noise_db: float = 0.05,
    envelope_db: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Ring transmission in dB, with coupler envelope and additive dB noise.

    Args:
        wavelength_nm: Wavelength grid.
        params: True ring parameters.
        rng: Seeded generator, so spectra are reproducible.
        noise_db: Standard deviation of Gaussian noise in dB.
        envelope_db: Optional envelope; defaults to ``coupler_envelope``.

    Returns:
        Detected power relative to the laser, in dB.
    """
    wl = np.asarray(wavelength_nm, dtype=np.float64)
    if envelope_db is None:
        envelope_db = coupler_envelope(wl)
    ring_db = 10 * np.log10(all_pass_transmission(wl, params))
    return ring_db + envelope_db + rng.normal(0.0, noise_db, wl.size)


def sample_fabricated_ring(
    nominal: RingParameters,
    rng: np.random.Generator,
    n_eff_sigma: float = 2e-3,
    n_group_sigma: float = 1e-2,
    loss_sigma_db_per_cm: float = 0.5,
    self_coupling_sigma: float = 1e-3,
) -> RingParameters:
    """Draws an as-fabricated ring around the nominal design.

    The default standard deviations are illustrative, not foundry data: an
    ``n_eff`` spread of 2e-3 is roughly a few nm of SOI width variation.
    """
    return replace(
        nominal,
        n_eff=nominal.n_eff + rng.normal(0, n_eff_sigma),
        n_group=nominal.n_group + rng.normal(0, n_group_sigma),
        loss_db_per_cm=abs(
            nominal.loss_db_per_cm + rng.normal(0, loss_sigma_db_per_cm)
        ),
        self_coupling=float(
            np.clip(
                nominal.self_coupling + rng.normal(0, self_coupling_sigma),
                0.0,
                0.9999,
            )
        ),
    )
