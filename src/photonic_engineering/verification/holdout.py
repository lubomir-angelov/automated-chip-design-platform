"""Held-out evaluation of calibrated models against nominal design values.

Devices are split by group (die, or spatial tile on a single die) so that no
group contributes to both the fit and the evaluation. A population model is
built from the calibrated training devices and compared with the nominal
model on held-out devices.

Calibrated ``n_eff`` is known only modulo ``λ0/L`` (see
``optimization.calibration``), so it is averaged and compared on that circle.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from photonic_engineering.characterization.preprocessing import (
    NormalizedSpectrum,
)
from photonic_engineering.experimental_registry.models import DeviceIdentity
from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
    all_pass_transmission,
    free_spectral_range_nm,
    loaded_q,
)

_NM_PER_UM = 1e3
_UM_PER_MM = 1e3


@dataclass(frozen=True)
class HoldoutComparison:
    """Mean absolute prediction error on held-out devices for one quantity."""

    quantity: str
    unit: str
    nominal_error: float
    calibrated_error: float

    @property
    def reduction(self) -> float:
        """Fractional error reduction of the calibrated model vs nominal."""
        return 1 - self.calibrated_error / self.nominal_error


def holdout_groups(
    devices: Sequence[DeviceIdentity], tile_mm: float | None = None
) -> list[str]:
    """Assigns each device to an evaluation group.

    Args:
        devices: Device identities, in analysis order.
        tile_mm: If given, devices on the same die are further grouped into
            square tiles of this size, for single-die datasets where
            variation is spatially correlated.

    Raises:
        ValueError: Tiling requested for a device without coordinates.
    """
    if tile_mm is None:
        return [f"{d.wafer}/{d.die}" for d in devices]
    groups = []
    for d in devices:
        if d.x_um is None or d.y_um is None:
            raise ValueError(f"Device {d.device!r} has no on-die coordinates.")
        tile_x = int(d.x_um // (tile_mm * _UM_PER_MM))
        tile_y = int(d.y_um // (tile_mm * _UM_PER_MM))
        groups.append(f"{d.wafer}/{d.die}/tile_{tile_x}_{tile_y}")
    return groups


def split_groups(
    groups: Sequence[str], test_fraction: float, seed: int
) -> NDArray[np.bool_]:
    """Returns a test mask that keeps every group wholly in train or test.

    Raises:
        ValueError: Fewer than two groups, or a fraction outside (0, 1).
    """
    if not 0 < test_fraction < 1:
        raise ValueError(
            f"test_fraction must be in (0, 1); got {test_fraction}."
        )
    unique = np.array(sorted(set(groups)))
    if unique.size < 2:
        raise ValueError(
            f"Need at least two groups for a held-out split; got {unique.size}."
        )
    n_test = min(max(1, round(test_fraction * unique.size)), unique.size - 1)
    rng = np.random.default_rng(seed)
    test_groups = set(rng.choice(unique, size=n_test, replace=False))
    return np.array([group in test_groups for group in groups])


def population_model(devices: Sequence[RingParameters]) -> RingParameters:
    """Typical device: circular mean ``n_eff``, median of other parameters.

    Raises:
        ValueError: ``devices`` is empty.
    """
    if not devices:
        raise ValueError("Population model needs at least one device.")
    reference = devices[0]
    period = _n_eff_period(reference)
    angles = 2 * np.pi * np.array([d.n_eff for d in devices]) / period
    mean_angle = np.angle(np.mean(np.exp(1j * angles)))
    # Unwrap the mean onto the branch of the first device for readability.
    offset = np.angle(np.exp(1j * (mean_angle - angles[0])))
    return replace(
        reference,
        n_eff=reference.n_eff + float(offset) * period / (2 * np.pi),
        n_group=float(np.median([d.n_group for d in devices])),
        loss_db_per_cm=float(np.median([d.loss_db_per_cm for d in devices])),
        self_coupling=float(np.median([d.self_coupling for d in devices])),
        self_coupling_slope_per_nm=float(
            np.median([d.self_coupling_slope_per_nm for d in devices])
        ),
        group_index_slope_per_nm=float(
            np.median([d.group_index_slope_per_nm for d in devices])
        ),
    )


def compare_on_holdout(
    nominal: RingParameters,
    calibrated: RingParameters,
    measured: Sequence[RingParameters],
    spectra: Sequence[NormalizedSpectrum],
) -> list[HoldoutComparison]:
    """Compares nominal and calibrated predictions on held-out devices.

    Args:
        nominal: Design-intent model.
        calibrated: Model built from training devices only.
        measured: Calibrated parameters of each held-out device, used as the
            measurement-derived reference.
        spectra: Normalised spectra of the same held-out devices.
    """

    def errors(model: RingParameters) -> dict[str, float]:
        result = {
            quantity: float(
                np.mean([abs(value(model) - value(m)) for m in measured])
            )
            for quantity, (_, value) in _PARAMETER_QUANTITIES.items()
        }
        result["resonance_detuning_nm"] = float(
            np.mean([abs(_detuning_nm(model, m)) for m in measured])
        )
        result["transmission_rms"] = float(
            np.mean([_rms(model, spectrum) for spectrum in spectra])
        )
        return result

    units = {q: unit for q, (unit, _) in _PARAMETER_QUANTITIES.items()}
    units |= {"resonance_detuning_nm": "nm", "transmission_rms": "linear"}
    nominal_errors, calibrated_errors = errors(nominal), errors(calibrated)
    return [
        HoldoutComparison(
            quantity,
            unit,
            nominal_errors[quantity],
            calibrated_errors[quantity],
        )
        for quantity, unit in units.items()
    ]


def _n_eff_period(params: RingParameters) -> float:
    return params.center_wavelength_nm / (params.length_um * _NM_PER_UM)


def _loaded_q(params: RingParameters) -> float:
    lam0 = params.center_wavelength_nm
    fsr = free_spectral_range_nm(lam0, params.n_group, params.length_um)
    return loaded_q(
        lam0, fsr, params.round_trip_amplitude, params.self_coupling
    )


def _detuning_nm(model: RingParameters, device: RingParameters) -> float:
    """Wavelength offset between nearest resonances of ``model`` and device."""
    period = _n_eff_period(device)
    phase = 2 * np.pi * (model.n_eff - device.n_eff) / period
    wrapped = float(np.angle(np.exp(1j * phase)))
    fsr = free_spectral_range_nm(
        device.center_wavelength_nm, device.n_group, device.length_um
    )
    # A higher n_eff moves resonances to longer wavelengths.
    return wrapped / (2 * np.pi) * fsr


def _rms(model: RingParameters, spectrum: NormalizedSpectrum) -> float:
    residual = (
        all_pass_transmission(spectrum.wavelength_nm, model)
        - spectrum.transmission
    )
    return float(np.sqrt(np.mean(residual**2)))


_PARAMETER_QUANTITIES: dict[
    str, tuple[str, Callable[[RingParameters], float]]
] = {
    "n_group": ("", lambda p: p.n_group),
    "loss_db_per_cm": ("dB/cm", lambda p: p.loss_db_per_cm),
    "self_coupling": ("", lambda p: p.self_coupling),
    "loaded_q": ("", _loaded_q),
}
