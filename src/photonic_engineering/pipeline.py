"""Per-device analysis: normalise, extract resonances, calibrate.

Composes the characterization and calibration stages for registered
measurements and flattens the results into one table row per device.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from photonic_engineering.characterization.parameter_extraction import (
    ExtractionError,
    ResonanceFit,
    extract_resonances,
)
from photonic_engineering.characterization.preprocessing import (
    NormalizedSpectrum,
    normalize_envelope,
)
from photonic_engineering.experimental_registry.models import (
    MeasurementRecord,
)
from photonic_engineering.experimental_registry.registry import (
    MeasurementRegistry,
)
from photonic_engineering.optimization.calibration import (
    CalibrationError,
    CalibrationResult,
    calibrate_ring,
)
from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
)
from photonic_engineering.verification.holdout import (
    HoldoutComparison,
    compare_on_holdout,
    holdout_groups,
    population_model,
    split_groups,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceAnalysis:
    """Analysis of one measurement; ``error`` is set when a stage failed."""

    record: MeasurementRecord
    nominal: RingParameters
    spectrum: NormalizedSpectrum
    resonances: list[ResonanceFit]
    calibration: CalibrationResult | None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        """Calibration finished, converged and stayed off its bounds."""
        return (
            self.calibration is not None
            and self.calibration.converged
            and not self.calibration.at_bound
        )


def analyze_measurement(
    registry: MeasurementRegistry,
    record: MeasurementRecord,
    fit_dispersion: bool = False,
) -> DeviceAnalysis:
    """Runs normalisation, extraction and calibration for one measurement.

    The nominal model comes from ``record.nominal_design``. Extraction and
    calibration failures are returned in ``DeviceAnalysis.error`` so one bad
    spectrum does not stop a batch. ``fit_dispersion`` is passed to
    ``calibrate_ring``.
    """
    nominal = RingParameters.from_design(record.nominal_design)
    spectrum = normalize_envelope(registry.load_spectrum(record.measurement_id))
    resonances: list[ResonanceFit] = []
    try:
        resonances = extract_resonances(spectrum)
        calibration = calibrate_ring(
            spectrum, resonances, nominal, fit_dispersion
        )
    except (ExtractionError, CalibrationError) as error:
        logger.info("%s: %s", record.device.device, error)
        return DeviceAnalysis(
            record, nominal, spectrum, resonances, None, str(error)
        )
    return DeviceAnalysis(record, nominal, spectrum, resonances, calibration)


def summary_frame(analyses: list[DeviceAnalysis]) -> pd.DataFrame:
    """One row per device with identity, resonance and calibration values.

    Resonance columns describe the resonance nearest the nominal reference
    wavelength. Calibration columns are NaN when calibration failed.
    """
    return pd.DataFrame([_summary_row(analysis) for analysis in analyses])


def _summary_row(analysis: DeviceAnalysis) -> dict[str, object]:
    record = analysis.record
    row: dict[str, object] = {
        "measurement_id": record.measurement_id,
        "dataset": record.dataset,
        "wafer": record.device.wafer,
        "die": record.device.die,
        "device": record.device.device,
        "x_um": record.device.x_um,
        "y_um": record.device.y_um,
        "n_resonances": len(analysis.resonances),
        "succeeded": analysis.succeeded,
        "error": analysis.error,
    }
    if analysis.resonances:
        lam0 = analysis.nominal.center_wavelength_nm
        center = min(
            analysis.resonances, key=lambda r: abs(r.wavelength_nm - lam0)
        )
        row |= {
            "resonance_nm": center.wavelength_nm,
            "fsr_nm": center.fsr_nm,
            "loaded_q": center.loaded_q,
            "extinction_ratio_db": center.extinction_ratio_db,
        }
    calibration = analysis.calibration
    if calibration is not None:
        fitted, mirror = calibration.parameters, calibration.mirror
        row |= {
            "n_eff": fitted.n_eff,
            "n_group": fitted.n_group,
            "loss_db_per_cm": fitted.loss_db_per_cm,
            "self_coupling": fitted.self_coupling,
            "self_coupling_slope_per_nm": fitted.self_coupling_slope_per_nm,
            "group_index_slope_per_nm": fitted.group_index_slope_per_nm,
            "mirror_loss_db_per_cm": (
                None if mirror is None else mirror.loss_db_per_cm
            ),
            "mirror_self_coupling": (
                None if mirror is None else mirror.self_coupling
            ),
            "mode_order": calibration.mode_order,
            "rms_residual": calibration.rms_residual,
            "nominal_rms_residual": calibration.nominal_rms_residual,
            "converged": calibration.converged,
            "at_bound": calibration.at_bound,
        }
        for name, (low, high) in calibration.confidence_95.items():
            row[f"{name}_ci95_halfwidth"] = (high - low) / 2
    return row


def success_rate(analyses: list[DeviceAnalysis]) -> float:
    """Fraction of analyses that succeeded; NaN for an empty batch."""
    if not analyses:
        return float("nan")
    return float(np.mean([analysis.succeeded for analysis in analyses]))


@dataclass(frozen=True)
class HoldoutReport:
    """Held-out comparison with the split that produced it."""

    comparisons: list[HoldoutComparison]
    n_train_devices: int
    n_test_devices: int
    n_train_groups: int
    n_test_groups: int


def analyze_dataset(
    registry: MeasurementRegistry,
    dataset: str,
    fit_dispersion: bool = False,
) -> list[DeviceAnalysis]:
    """Analyses every registered measurement of ``dataset``, ordered by device.

    Raises:
        KeyError: The registry holds no measurement for ``dataset``.
    """
    records = [r for r in registry.records() if r.dataset == dataset]
    if not records:
        raise KeyError(f"No measurements registered for dataset {dataset!r}.")
    records.sort(key=lambda r: (r.device.wafer, r.device.die, r.device.device))
    analyses = [
        analyze_measurement(registry, record, fit_dispersion)
        for record in records
    ]
    logger.info(
        "Analysed %d measurements of %s; success rate %.3f",
        len(analyses),
        dataset,
        success_rate(analyses),
    )
    return analyses


def evaluate_holdout(
    analyses: list[DeviceAnalysis],
    test_fraction: float,
    seed: int,
    tile_mm: float | None = None,
) -> HoldoutReport:
    """Builds a population model on train groups and scores it on the rest.

    Only successful analyses take part. Groups are dies, or spatial tiles of
    ``tile_mm`` when given (see ``verification.holdout.holdout_groups``).

    Raises:
        ValueError: Devices have different nominal designs, or the split
            cannot be made.
    """
    usable = [a for a in analyses if a.succeeded and a.calibration is not None]
    nominals = {a.nominal for a in usable}
    if len(nominals) != 1:
        raise ValueError(
            f"Held-out evaluation needs one shared nominal design; "
            f"found {len(nominals)}."
        )
    groups = holdout_groups([a.record.device for a in usable], tile_mm)
    is_test = split_groups(groups, test_fraction, seed)
    train = [a for a, test in zip(usable, is_test, strict=True) if not test]
    test = [a for a, test in zip(usable, is_test, strict=True) if test]
    calibrated = population_model([_fitted(a) for a in train])
    comparisons = compare_on_holdout(
        nominal=nominals.pop(),
        calibrated=calibrated,
        measured=[_fitted(a) for a in test],
        spectra=[a.spectrum for a in test],
    )
    test_groups = {g for g, t in zip(groups, is_test, strict=True) if t}
    return HoldoutReport(
        comparisons=comparisons,
        n_train_devices=len(train),
        n_test_devices=len(test),
        n_train_groups=len(set(groups) - test_groups),
        n_test_groups=len(test_groups),
    )


def _fitted(analysis: DeviceAnalysis) -> RingParameters:
    if analysis.calibration is None:
        raise ValueError(f"{analysis.record.device.device} was not calibrated.")
    return analysis.calibration.parameters
