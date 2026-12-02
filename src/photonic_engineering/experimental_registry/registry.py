"""Append-only local registry of raw spectra and their provenance.

Layout under the registry root::

    spectra/<measurement_id>.parquet   raw samples (wavelength_nm, power)
    records/<measurement_id>.json      MeasurementRecord

Raw spectra are immutable: registering identical samples again returns the
existing record, and registering them with different metadata is an error.
"""

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from photonic_engineering.experimental_registry.models import (
    MeasurementMetadata,
    MeasurementRecord,
    PowerUnit,
    Spectrum,
)

logger = logging.getLogger(__name__)

_ID_LENGTH = 16


class RegistryConflictError(RuntimeError):
    """Raised when stored samples would be relabelled with new metadata."""


class MeasurementRegistry:
    """Stores raw spectra with provenance in a local directory."""

    def __init__(self, root: Path) -> None:
        """Opens or creates a registry at ``root``."""
        self.root = root
        self._spectra = root / "spectra"
        self._records = root / "records"
        self._spectra.mkdir(parents=True, exist_ok=True)
        self._records.mkdir(parents=True, exist_ok=True)

    def register(
        self, spectrum: Spectrum, metadata: MeasurementMetadata
    ) -> MeasurementRecord:
        """Stores a raw spectrum, or returns the identical existing entry.

        Raises:
            RegistryConflictError: The same samples are already registered
                with different metadata.
        """
        digest = spectrum.sha256()
        record = MeasurementRecord(
            **metadata.model_dump(),
            measurement_id=digest[:_ID_LENGTH],
            data_sha256=digest,
            power_unit=spectrum.power_unit,
        )
        record_path = self._record_path(record.measurement_id)
        if record_path.exists():
            existing = self.record(record.measurement_id)
            if existing != record:
                raise RegistryConflictError(
                    f"Measurement {record.measurement_id} is already "
                    f"registered for device {existing.device.device!r} "
                    f"with different metadata."
                )
            return existing

        frame = pd.DataFrame(
            {"wavelength_nm": spectrum.wavelength_nm, "power": spectrum.power}
        )
        spectrum_path = self._spectrum_path(record.measurement_id)
        _write_atomic(spectrum_path, frame.to_parquet(index=False))
        # The record is written last: its presence marks a complete entry.
        _write_atomic(record_path, record.model_dump_json(indent=2).encode())
        logger.info(
            "Registered measurement %s (dataset=%s, die=%s, device=%s)",
            record.measurement_id,
            record.dataset,
            record.device.die,
            record.device.device,
        )
        return record

    def record(self, measurement_id: str) -> MeasurementRecord:
        """Returns the stored record.

        Raises:
            KeyError: No measurement with this id is registered.
        """
        path = self._record_path(measurement_id)
        if not path.exists():
            raise KeyError(f"Unknown measurement id {measurement_id!r}.")
        return MeasurementRecord.model_validate_json(path.read_text())

    def records(self) -> list[MeasurementRecord]:
        """Returns all records, ordered by measurement id."""
        return [
            MeasurementRecord.model_validate_json(path.read_text())
            for path in sorted(self._records.glob("*.json"))
        ]

    def load_spectrum(self, measurement_id: str) -> Spectrum:
        """Loads the raw samples for a registered measurement."""
        record = self.record(measurement_id)
        frame = pd.read_parquet(self._spectrum_path(measurement_id))
        return Spectrum(
            wavelength_nm=frame["wavelength_nm"].to_numpy(np.float64),
            power=frame["power"].to_numpy(np.float64),
            power_unit=PowerUnit(record.power_unit),
        )

    def _record_path(self, measurement_id: str) -> Path:
        return self._records / f"{measurement_id}.json"

    def _spectrum_path(self, measurement_id: str) -> Path:
        return self._spectra / f"{measurement_id}.parquet"


def _write_atomic(path: Path, content: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)
