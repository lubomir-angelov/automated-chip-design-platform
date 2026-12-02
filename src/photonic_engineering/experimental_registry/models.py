"""Data contracts for measured spectra and their provenance."""

import hashlib
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict


class PowerUnit(StrEnum):
    """Unit of a detected power column. Declared at ingestion, never guessed."""

    DB = "dB"
    DBM = "dBm"
    LINEAR = "linear"


class ProcessProvenance(BaseModel):
    """Fabrication process that produced the measured device."""

    model_config = ConfigDict(frozen=True)

    foundry: str
    platform: str
    pdk: str | None = None
    pdk_version: str | None = None
    synthetic: bool = False


class DeviceIdentity(BaseModel):
    """Physical location and name of a measured device.

    ``die_x``/``die_y`` index the die on the wafer; ``x_um``/``y_um`` locate
    the device on its die, in the coordinate frame of the layout.
    """

    model_config = ConfigDict(frozen=True)

    wafer: str
    die: str
    device: str
    die_x: int | None = None
    die_y: int | None = None
    x_um: float | None = None
    y_um: float | None = None


class MeasurementMetadata(BaseModel):
    """Provenance supplied by the caller when registering a spectrum.

    ``nominal_design`` holds design-intent values keyed with units, e.g.
    ``{"radius_um": 10.0, "gap_nm": 200.0}``, plus any nominal compact-model
    parameters (see ``RingParameters.from_design``).
    """

    model_config = ConfigDict(frozen=True)

    dataset: str
    process: ProcessProvenance
    device: DeviceIdentity
    source_file: str | None = None
    instrument: str | None = None
    temperature_c: float | None = None
    polarization: Literal["TE", "TM"] | None = None
    measured_at: datetime | None = None
    nominal_design: dict[str, float] = {}


class MeasurementRecord(MeasurementMetadata):
    """Registry entry: metadata plus the identity of the stored samples."""

    measurement_id: str
    data_sha256: str
    power_unit: PowerUnit


@dataclass(frozen=True)
class Spectrum:
    """A raw swept-wavelength power measurement."""

    wavelength_nm: NDArray[np.float64]
    power: NDArray[np.float64]
    power_unit: PowerUnit

    def __post_init__(self) -> None:
        """Validates matching, non-empty, finite 1-D arrays."""
        if self.wavelength_nm.ndim != 1 or self.power.ndim != 1:
            raise ValueError("Spectrum arrays must be one-dimensional.")
        if self.wavelength_nm.size != self.power.size:
            raise ValueError(
                f"Spectrum length mismatch: {self.wavelength_nm.size} "
                f"wavelengths vs {self.power.size} power samples."
            )
        if self.wavelength_nm.size == 0:
            raise ValueError("Spectrum is empty.")
        if not (
            np.isfinite(self.wavelength_nm).all()
            and np.isfinite(self.power).all()
        ):
            raise ValueError("Spectrum contains non-finite values.")

    def sha256(self) -> str:
        """Content hash over the float64 samples and the power unit."""
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(self.wavelength_nm, "<f8").data)
        digest.update(np.ascontiguousarray(self.power, "<f8").data)
        digest.update(self.power_unit.value.encode())
        return digest.hexdigest()
