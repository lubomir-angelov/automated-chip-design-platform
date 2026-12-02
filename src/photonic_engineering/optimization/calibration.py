"""Calibration of the ring compact model against a measured spectrum.

Minimises ``Σ [T_meas(λ_i) − T_model(λ_i; θ)]²`` over
``θ = (n_eff, n_group, loss_db_per_cm, self_coupling)`` with bounds; the
ring length and reference wavelength stay at their nominal values.

Two ambiguities are inherent to a single intensity spectrum and are
reported, not hidden:

* ``n_eff`` is known only modulo ``λ/L``. The mode order is taken as the one
  closest to the nominal design and returned with the result.
* Swapping ``a`` and ``t`` gives the same spectrum. The coupling regime is
  taken from the nominal design, and the mirror solution is returned too.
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
    loss_from_amplitude,
)

logger = logging.getLogger(__name__)

PARAMETER_NAMES = ("n_eff", "n_group", "loss_db_per_cm", "self_coupling")
_Z_95 = 1.959964
_NM_PER_UM = 1e3
_BOUND_MARGIN = 1e-9


class CalibrationError(ValueError):
    """Raised when the resonances are inconsistent with the nominal model."""


@dataclass(frozen=True)
class CalibrationResult:
    """Calibrated ring parameters with uncertainty and fit diagnostics.

    Attributes:
        parameters: Best fit in the nominal design's coupling regime.
        mirror: Equal-cost solution with ``a`` and ``t`` swapped.
        initial: Starting point derived from the resonance fits.
        bounds: Lower and upper bound per parameter.
        mode_order: Azimuthal order of the resonance nearest the reference
            wavelength, fixing the ``n_eff`` branch.
        confidence_95: Asymptotic normal 95 % interval per parameter.
        correlation: Parameter correlation matrix, ordered as
            ``PARAMETER_NAMES``.
        rms_residual: RMS transmission error of the calibrated model.
        nominal_rms_residual: RMS transmission error of the nominal model.
        converged: Whether the optimiser reported success.
        at_bound: Whether any parameter finished on a bound.
        stop_reason: Optimiser termination message.
    """

    parameters: RingParameters
    mirror: RingParameters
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
) -> CalibrationResult:
    """Fits the ring compact model to one normalised spectrum.

    Args:
        spectrum: Envelope-normalised measurement.
        resonances: Resonance fits from the same spectrum, at least two.
        nominal: Design-intent parameters; supply length, reference
            wavelength, the mode-order prior and the coupling regime.

    Raises:
        CalibrationError: Fewer than two resonances, or their spacing does
            not match consecutive mode orders of the nominal model.
    """
    initial, mode_order = _initial_guess(resonances, nominal)
    length_nm = nominal.length_um * _NM_PER_UM
    # Bounds keep n_eff on the chosen mode-order branch.
    n_eff_half_range = nominal.center_wavelength_nm / (2 * length_nm)
    lower = np.array([initial.n_eff - n_eff_half_range, 1.0, 0.0, 0.0])
    upper = np.array([initial.n_eff + n_eff_half_range, 10.0, 1e3, 1.0])
    x0 = np.clip(
        [getattr(initial, name) for name in PARAMETER_NAMES],
        lower + _BOUND_MARGIN,
        upper - _BOUND_MARGIN,
    )

    def model(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return all_pass_transmission(
            spectrum.wavelength_nm, _with_values(nominal, x)
        )

    def residual(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return model(x) - spectrum.transmission

    result = least_squares(
        residual, x0, bounds=(lower, upper), x_scale="jac", method="trf"
    )
    covariance = parameter_covariance(result)
    stderr = np.sqrt(np.diag(covariance))
    fitted = _with_values(nominal, result.x)
    nominal_model = all_pass_transmission(spectrum.wavelength_nm, nominal)
    nominal_residual = nominal_model - spectrum.transmission

    calibration = CalibrationResult(
        parameters=fitted,
        mirror=_mirror(fitted),
        initial=initial,
        bounds={
            name: (float(low), float(high))
            for name, low, high in zip(
                PARAMETER_NAMES, lower, upper, strict=True
            )
        },
        mode_order=mode_order,
        confidence_95={
            name: (float(value - _Z_95 * err), float(value + _Z_95 * err))
            for name, value, err in zip(
                PARAMETER_NAMES, result.x, stderr, strict=True
            )
        },
        correlation=covariance / np.outer(stderr, stderr),
        rms_residual=_rms(result.fun),
        nominal_rms_residual=_rms(nominal_residual),
        converged=bool(result.success),
        at_bound=hit_bound(result),
        stop_reason=str(result.message),
    )
    if not calibration.converged or calibration.at_bound:
        logger.warning(
            "Calibration needs review: converged=%s, at_bound=%s (%s)",
            calibration.converged,
            calibration.at_bound,
            calibration.stop_reason,
        )
    return calibration


def _initial_guess(
    resonances: list[ResonanceFit], nominal: RingParameters
) -> tuple[RingParameters, int]:
    """Derives n_eff, n_group and coupling from fitted resonances.

    Each resonance satisfies ``n_eff(λ_m) · L = m · λ_m``. Mode orders come
    from the nominal dispersion; a straight-line fit of ``n_eff(λ_m)`` then
    gives ``n_eff`` at the reference wavelength and ``n_group``.
    """
    if len(resonances) < 2:
        raise CalibrationError(
            f"Calibration needs at least two resonances; got {len(resonances)}."
        )
    wavelength = np.array([r.wavelength_nm for r in resonances])
    length_nm = nominal.length_um * _NM_PER_UM
    orders = np.rint(
        effective_index(wavelength, nominal) * length_nm / wavelength
    )
    if not np.all(np.diff(orders) == -1):
        raise CalibrationError(
            f"Resonances at {np.round(wavelength, 3).tolist()} nm map to "
            f"mode orders {orders.astype(int).tolist()} under the nominal "
            f"model; expected consecutive orders. Check nominal n_eff, "
            f"n_group and length."
        )
    n_eff_at_resonance = orders * wavelength / length_nm
    lam0 = nominal.center_wavelength_nm
    slope, n_eff = np.polyfit((wavelength - lam0) / lam0, n_eff_at_resonance, 1)
    # n_eff(λ) = n_eff0 − (n_g − n_eff0)(λ − λ0)/λ0, so slope = n_eff0 − n_g.
    n_group = n_eff - slope

    low = float(np.median([r.amplitude_low for r in resonances]))
    high = float(np.median([r.amplitude_high for r in resonances]))
    under_coupled = nominal.self_coupling >= nominal.round_trip_amplitude
    amplitude, self_coupling = (low, high) if under_coupled else (high, low)

    nearest = int(np.argmin(np.abs(wavelength - lam0)))
    initial = replace(
        nominal,
        n_eff=float(n_eff),
        n_group=float(n_group),
        loss_db_per_cm=loss_from_amplitude(amplitude, nominal.length_um),
        self_coupling=self_coupling,
    )
    return initial, int(orders[nearest])


def _with_values(
    template: RingParameters, values: NDArray[np.float64]
) -> RingParameters:
    return replace(
        template,
        **{n: float(v) for n, v in zip(PARAMETER_NAMES, values, strict=True)},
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
