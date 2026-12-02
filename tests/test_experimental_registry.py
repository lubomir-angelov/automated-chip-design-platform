from pathlib import Path

import numpy as np
import pytest

from photonic_engineering.experimental_registry.models import (
    DeviceIdentity,
    MeasurementMetadata,
    PowerUnit,
    ProcessProvenance,
    Spectrum,
)
from photonic_engineering.experimental_registry.registry import (
    MeasurementRegistry,
    RegistryConflictError,
)


def _metadata(device: str = "ring_1") -> MeasurementMetadata:
    return MeasurementMetadata(
        dataset="unit-test",
        process=ProcessProvenance(
            foundry="none", platform="SOI 220 nm", synthetic=True
        ),
        device=DeviceIdentity(wafer="W0", die="D0", device=device),
        nominal_design={"radius_um": 10.0},
    )


def _spectrum() -> Spectrum:
    wavelength = np.linspace(1500, 1600, 11)
    return Spectrum(wavelength, -np.ones(11), PowerUnit.DBM)


def test_spectrum_round_trips_unchanged(tmp_path: Path) -> None:
    registry = MeasurementRegistry(tmp_path)
    record = registry.register(_spectrum(), _metadata())

    loaded = registry.load_spectrum(record.measurement_id)
    np.testing.assert_array_equal(
        loaded.wavelength_nm, _spectrum().wavelength_nm
    )
    np.testing.assert_array_equal(loaded.power, _spectrum().power)
    assert loaded.power_unit is PowerUnit.DBM
    assert loaded.sha256() == record.data_sha256
    assert MeasurementRegistry(tmp_path).records() == [record]


def test_reregistering_identical_data_is_idempotent(tmp_path: Path) -> None:
    registry = MeasurementRegistry(tmp_path)
    first = registry.register(_spectrum(), _metadata())
    assert registry.register(_spectrum(), _metadata()) == first
    assert len(registry.records()) == 1


def test_relabelling_stored_data_is_rejected(tmp_path: Path) -> None:
    registry = MeasurementRegistry(tmp_path)
    registry.register(_spectrum(), _metadata())
    with pytest.raises(RegistryConflictError):
        registry.register(_spectrum(), _metadata(device="ring_2"))


def test_unknown_id_raises_key_error(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        MeasurementRegistry(tmp_path).record("missing")


def test_spectrum_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        Spectrum(np.arange(3.0), np.arange(2.0), PowerUnit.DB)
