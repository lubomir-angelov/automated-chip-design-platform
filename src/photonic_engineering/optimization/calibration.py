"""Calibration of the ring compact model against a measured spectrum.

Minimises ``Σ [T_meas(λ_i) − T_model(λ_i; θ)]²`` over
``θ = (n_eff, n_group, loss_db_per_cm, self_coupling)``, optionally with
the dispersion terms ``group_index_slope_per_nm`` and
``self_coupling_slope_per_nm``, within bounds; the ring length and reference
wavelength stay at their nominal values.

Two ambiguities are inherent to a single intensity spectrum and are
reported, not hidden:

* ``n_eff`` is known only modulo ``λ/L``. The mode order is taken as the one
  closest to the nominal design and returned with the result.
* With wavelength-independent ``t``, swapping ``a`` and ``t`` gives the
  same spectrum. The coupling regime is taken from the nominal design, and
  the mirror solution is returned too. Fitting coupler dispersion assumes
  loss is constant over the band while coupling is not, which breaks the
  symmetry; no mirror solution exists then.
"""

import logging
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from photonic_engineering.characterization.parameter_extraction import (
    ResonanceFit,
)
from photonic_engineering.characterization.preprocessing import (
    NormalizedSpectrum,
)
from photonic_engineering.fitting import hit_bound, parameter_covariance
from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
    all_pass_transmission,
    effective_index,
    free_spectral_range_nm,
    loss_from_amplitude,
)

logger = logging.getLogger(__name__)

PARAMETER_NAMES = ("n_eff", "n_group", "loss_db_per_cm", "self_coupling")
DISPERSION_PARAMETERS = (
    "group_index_slope_per_nm",
    "self_coupling_slope_per_nm",
)
_Z_95 = 1.959964
_NM_PER_UM = 1e3
_BOUND_MARGIN = 1e-9
_MAX_FSR_MISMATCH = 0.2
_MAX_COUPLING_SLOPE_PER_NM = 2e-3
_MAX_GROUP_INDEX_SLOPE_PER_NM = 5e-3


class CalibrationError(ValueError):
    """Raised when the resonances are inconsistent with the nominal model."""


@dataclass(frozen=True)
class CalibrationResult:
    """Calibrated ring parameters with uncertainty and fit diagnostics.

    Attributes:
        parameters: Best fit in the nominal design's coupling regime.
        mirror: Equal-cost solution with ``a`` and ``t`` swapped, or
            ``None`` when ``t`` is wavelength-dependent.
        parameter_names: Fitted parameters, in ``correlation`` order.
        initial: Starting point derived from the resonance fits.
        bounds: Lower and upper bound per parameter.
        mode_order: Azimuthal order of the resonance nearest the reference
            wavelength, fixing the ``n_eff`` branch.
        confidence_95: Asymptotic normal 95 % interval per parameter.
        correlation: Parameter correlation matrix.
        rms_residual: RMS transmission error of the calibrated model.
        nominal_rms_residual: RMS transmission error of the nominal model.
        converged: Whether the optimiser reported success.
        at_bound: Whether any parameter finished on a bound.
        stop_reason: Optimiser termination message.
    """

    parameters: RingParameters
    mirror: RingParameters | None
    parameter_names: tuple[str, ...]
    initial: RingParameters
    bounds: dict[str, tuple[float, float]]
    mode_order: int
    confidence_95: dict[str, tuple[float, float]]
    correlation: NDArray[np.float64]
    rms_residual: float
    nominal_rms_residual: float
    converged: bool
    at_bound: bool
    stop_reason: str

    @property
    def error_reduction(self) -> float:
        """Fractional RMS error reduction relative to the nominal model."""
        return 1 - self.rms_residual / self.nominal_rms_residual


def calibrate_ring(
    spectrum: NormalizedSpectrum,
    resonances: list[ResonanceFit],
    nominal: RingParameters,
    fit_dispersion: bool = False,
) -> CalibrationResult:
    """Fits the ring compact model to one normalised spectrum.

    Args:
        spectrum: Envelope-normalised measurement.
        resonances: Resonance fits from the same spectrum, at least two.
        nominal: Design-intent parameters; supply length, reference
            wavelength, the mode-order prior and the coupling regime.
        fit_dispersion: Also fit ``DISPERSION_PARAMETERS``. Use for
            broadband sweeps: group-index dispersion shifts band-edge
            resonances by a sizeable fraction of a linewidth, and coupler
            dispersion changes extinction and Q across the band.

    Raises:
        CalibrationError: Fewer than two resonances, a nominal FSR far from
            the measured one, or dips closer than one FSR.
    """
    initial, mode_order = _initial_guess(resonances, nominal, fit_dispersion)
    names = PARAMETER_NAMES + (DISPERSION_PARAMETERS if fit_dispersion else ())
    length_nm = nominal.length_um * _NM_PER_UM
    # Bounds keep n_eff on the chosen mode-order branch.
    n_eff_half_range = nominal.center_wavelength_nm / (2 * length_nm)
    bounds = {
        "n_eff": (
            initial.n_eff - n_eff_half_range,
            initial.n_eff + n_eff_half_range,
        ),
        "n_group": (1.0, 10.0),
        "loss_db_per_cm": (0.0, 1e3),
        "self_coupling": (0.0, 1.0),
        "group_index_slope_per_nm": (
            -_MAX_GROUP_INDEX_SLOPE_PER_NM,
            _MAX_GROUP_INDEX_SLOPE_PER_NM,
        ),
        "self_coupling_slope_per_nm": (
            -_MAX_COUPLING_SLOPE_PER_NM,
            _MAX_COUPLING_SLOPE_PER_NM,
        ),
    }
    lower = np.array([bounds[name][0] for name in names])
    upper = np.array([bounds[name][1] for name in names])
    x0 = np.clip(
        [getattr(initial, name) for name in names],
        lower + _BOUND_MARGIN,
        upper - _BOUND_MARGIN,
    )

    def model(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return all_pass_transmission(
            spectrum.wavelength_nm, _with_values(nominal, names, x)
        )

    def residual(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return model(x) - spectrum.transmission

    result = least_squares(
        residual, x0, bounds=(lower, upper), x_scale="jac", method="trf"
    )
    covariance = parameter_covariance(result)
    stderr = np.sqrt(np.diag(covariance))
    fitted = _with_values(nominal, names, result.x)
    nominal_model = all_pass_transmission(spectrum.wavelength_nm, nominal)
    nominal_residual = nominal_model - spectrum.transmission

    calibration = CalibrationResult(
        parameters=fitted,
        mirror=None if fitted.self_coupling_slope_per_nm else _mirror(fitted),
        parameter_names=names,
        initial=initial,
        bounds={
            name: (float(bounds[name][0]), float(bounds[name][1]))
            for name in names
        },
        mode_order=mode_order,
        confidence_95={
            name: (float(value - _Z_95 * err), float(value + _Z_95 * err))
            for name, value, err in zip(names, result.x, stderr, strict=True)
        },
        correlation=covariance / np.outer(stderr, stderr),
        rms_residual=_rms(result.fun),
        nominal_rms_residual=_rms(nominal_residual),
        converged=bool(result.success),
        at_bound=hit_bound(result),
        stop_reason=str(result.message),
    )
    if not calibration.converged or calibration.at_bound:
        logger.info(
            "Calibration needs review: converged=%s, at_bound=%s (%s)",
            calibration.converged,
            calibration.at_bound,
            calibration.stop_reason,
        )
    return calibration


def _initial_guess(
    resonances: list[ResonanceFit],
    nominal: RingParameters,
    fit_dispersion: bool,
) -> tuple[RingParameters, int]:
    """Derives n_eff, n_group and coupling from fitted resonances.

    Each resonance satisfies ``n_eff(λ_m) · L = m · λ_m``. Relative mode
    orders follow from the resonance spacing; only the order of the
    resonance nearest the reference wavelength comes from the nominal
    dispersion. A straight-line fit of ``n_eff(λ_m)`` then gives ``n_eff``
    at the reference wavelength and ``n_group``; a quadratic fit adds
    ``group_index_slope_per_nm`` when dispersion is fitted.
    """
    if len(resonances) < 2:
        raise CalibrationError(
            f"Calibration needs at least two resonances; got {len(resonances)}."
        )
    wavelength = np.array([r.wavelength_nm for r in resonances])
    fsr = np.array([r.fsr_nm for r in resonances])
    lam0 = nominal.center_wavelength_nm
    nearest = int(np.argmin(np.abs(wavelength - lam0)))
    nominal_fsr = free_spectral_range_nm(
        wavelength[nearest], nominal.n_group, nominal.length_um
    )
    if abs(nominal_fsr / np.median(fsr) - 1) > _MAX_FSR_MISMATCH:
        raise CalibrationError(
            f"Nominal FSR {nominal_fsr:.3f} nm differs from the measured "
            f"{np.median(fsr):.3f} nm by more than {_MAX_FSR_MISMATCH:.0%}. "
            f"Check nominal n_group and length."
        )
    # Undetected dips leave gaps: neighbours spanning k FSRs differ by k.
    gaps = np.rint(np.diff(wavelength) / ((fsr[:-1] + fsr[1:]) / 2))
    if (gaps < 1).any():
        raise CalibrationError(
            f"Resonances at {np.round(wavelength, 3).tolist()} nm include "
            f"dips closer than one FSR."
        )
    fsr_steps = np.concatenate([[0.0], np.cumsum(gaps)])
    length_nm = nominal.length_um * _NM_PER_UM
    reference_order = np.rint(
        effective_index(wavelength[nearest], nominal)
        * length_nm
        / wavelength[nearest]
    )
    orders = reference_order - (fsr_steps - fsr_steps[nearest])
    n_eff_at_resonance = orders * wavelength / length_nm
    x = (wavelength - lam0) / lam0
    if fit_dispersion:
        curvature, slope, n_eff = np.polyfit(x, n_eff_at_resonance, 2)
        # Inverse of the x² term in ring_resonator.effective_index.
        group_index_slope = -2 * curvature / lam0
    else:
        slope, n_eff = np.polyfit(x, n_eff_at_resonance, 1)
        group_index_slope = nominal.group_index_slope_per_nm
    # n_eff(λ) = n_eff0 − (n_g − n_eff0)·x + ..., so slope = n_eff0 − n_g.
    n_group = n_eff - slope

    low = np.array([r.amplitude_low for r in resonances])
    high = np.array([r.amplitude_high for r in resonances])
    under_coupled = nominal.self_coupling >= nominal.round_trip_amplitude
    amplitude, coupling = (low, high) if under_coupled else (high, low)
    coupling_slope, coupling_at_lam0 = (
        np.polyfit(wavelength - lam0, coupling, 1)
        if fit_dispersion
        else (nominal.self_coupling_slope_per_nm, np.median(coupling))
    )

    initial = replace(
        nominal,
        n_eff=float(n_eff),
        n_group=float(n_group),
        loss_db_per_cm=loss_from_amplitude(
            float(np.median(amplitude)), nominal.length_um
        ),
        self_coupling=float(coupling_at_lam0),
        self_coupling_slope_per_nm=float(coupling_slope),
        group_index_slope_per_nm=float(group_index_slope),
    )
    return initial, int(orders[nearest])


def _with_values(
    template: RingParameters,
    names: tuple[str, ...],
    values: NDArray[np.float64],
) -> RingParameters:
    return replace(
        template,
        **{n: float(v) for n, v in zip(names, values, strict=True)},
    )


def _mirror(params: RingParameters) -> RingParameters:
    return replace(
        params,
        loss_db_per_cm=loss_from_amplitude(
            params.self_coupling, params.length_um
        ),
        self_coupling=params.round_trip_amplitude,
    )


def _rms(values: NDArray[np.float64]) -> float:
    return float(np.sqrt(np.mean(values**2)))
