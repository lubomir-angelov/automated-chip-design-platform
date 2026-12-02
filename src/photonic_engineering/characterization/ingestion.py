"""Readers that turn instrument export files into raw ``Spectrum`` objects.

Units are declared by the caller. Vendor-specific formats get their own
reader function returning the same ``Spectrum`` type.
"""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from photonic_engineering.experimental_registry.models import (
    PowerUnit,
    Spectrum,
)

WavelengthUnit = Literal["m", "um", "nm"]
_NM_PER_UNIT: dict[str, float] = {"m": 1e9, "um": 1e3, "nm": 1.0}


def read_csv_spectrum(
    path: Path,
    *,
    wavelength_column: str,
    power_column: str,
    power_unit: PowerUnit,
    wavelength_unit: WavelengthUnit = "nm",
) -> Spectrum:
    """Reads one swept spectrum from a delimited text file.

    Args:
        path: CSV file with a header row.
        wavelength_column: Header of the wavelength column.
        power_column: Header of the detected power column.
        power_unit: Unit of ``power_column``.
        wavelength_unit: Unit of ``wavelength_column``.

    Returns:
        The raw spectrum, with wavelengths converted to nm.

    Raises:
        ValueError: A named column is missing or the data is not a valid
            spectrum.
    """
    frame = pd.read_csv(path)
    missing = {wavelength_column, power_column} - set(frame.columns)
    if missing:
        raise ValueError(
            f"{path.name}: missing column(s) {sorted(missing)}; "
            f"available: {list(frame.columns)}."
        )
    wavelength = frame[wavelength_column].to_numpy(np.float64)
    return Spectrum(
        wavelength_nm=wavelength * _NM_PER_UNIT[wavelength_unit],
        power=frame[power_column].to_numpy(np.float64),
        power_unit=power_unit,
    )
