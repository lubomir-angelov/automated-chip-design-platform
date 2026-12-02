"""Reader for the UBC SiP-variability ring datasets (OFC 2014 design).

Source: https://github.com/lukasc-ubc/SiP-variability (MIT licence), from
L. Chrostowski et al., "Impact of Fabrication Non-Uniformity on Chip-Scale
Silicon Photonic Integrated Circuits", OFC 2014. Devices were fabricated by
IME A*STAR; this is **not** CORNERSTONE fabrication data.

Each archive holds one chip: ``<chip>_*/outputAlignGC1_Ring_x<X>_y<Y>.mat``
with ``wavelengths`` (m) and ``power_matrix`` (dBm, one column per detector
channel). Channel 1 is the through port; channel 2 is near the noise floor.
X and Y are on-chip positions in µm.
"""

import io
import re
import zipfile
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy.io

from photonic_engineering.experimental_registry.models import (
    DeviceIdentity,
    MeasurementMetadata,
    PowerUnit,
    ProcessProvenance,
    Spectrum,
)

DATASET_PREFIX = "ubc-sip-variability"

PROCESS = ProcessProvenance(
    foundry="IME A*STAR",
    platform="SOI 220 nm, 500 nm strip waveguide",
)

_RADIUS_UM = 12.0
_COUPLER_LENGTH_UM = 4.5

# Geometry is from the OFC 2014 paper. The compact-model values are priors,
# not paper data: n_eff and n_group are typical 500x220 nm TE values at
# 1550 nm. Loss and self-coupling select the over-coupled branch (t < a).
# Two observations on chip 10 support it: the under-coupled reading implies
# ~33 dB/cm, implausible for strip waveguides, and of the two per-resonance
# amplitudes it is the smaller one that falls with wavelength, as coupling
# does in a directional coupler, while the larger one, loss, stays flat.
DESIGN: dict[str, float] = {
    "radius_um": _RADIUS_UM,
    "coupler_length_um": _COUPLER_LENGTH_UM,
    "gap_nm": 200.0,
    "width_nm": 500.0,
    "thickness_nm": 220.0,
    "length_um": 2 * np.pi * _RADIUS_UM + 2 * _COUPLER_LENGTH_UM,
    "n_eff": 2.44,
    "n_group": 4.2,
    "loss_db_per_cm": 3.0,
    "self_coupling": 0.97,
    "center_wavelength_nm": 1550.0,
}

_THROUGH_CHANNEL = 0
_CHIP_PATTERN = re.compile(r"^(?P<wafer>.+)-(?P<die>chip\d+)")
_DEVICE_PATTERN = re.compile(
    r"/(?P<name>outputAlignGC1_Ring_x(?P<x>[-\d.]+)_y(?P<y>[-\d.]+))\.mat$"
)
_HEADER_DATE = re.compile(
    rb"Created on: (?P<date>\w{3} \w{3} +\d+ [\d:]+ \d{4})"
)


def read_chip_archive(
    archive: Path,
) -> Iterator[tuple[Spectrum, MeasurementMetadata]]:
    """Yields every ring spectrum in one chip archive with its provenance.

    Reads members in memory in name order; nothing is extracted to disk.

    Raises:
        ValueError: The archive name or a member does not follow the
            documented layout.
    """
    chip = _CHIP_PATTERN.match(archive.stem)
    if chip is None:
        raise ValueError(
            f"{archive.name}: expected '<wafer>-chip<N>...' in the file name."
        )
    with zipfile.ZipFile(archive) as bundle:
        members = sorted(
            name
            for name in bundle.namelist()
            if name.endswith(".mat") and not name.startswith("__MACOSX/")
        )
        for member in members:
            device = _DEVICE_PATTERN.search(member)
            if device is None:
                raise ValueError(f"{archive.name}: unexpected member {member}.")
            raw = bundle.read(member)
            yield (
                _spectrum(raw, member),
                MeasurementMetadata(
                    dataset=f"{DATASET_PREFIX}/{archive.stem}",
                    process=PROCESS,
                    device=DeviceIdentity(
                        wafer=chip["wafer"],
                        die=chip["die"],
                        device=device["name"].removeprefix("output"),
                        x_um=float(device["x"]),
                        y_um=float(device["y"]),
                    ),
                    source_file=f"{archive.name}:{member}",
                    polarization="TE",
                    measured_at=_file_creation_time(raw),
                    nominal_design=DESIGN,
                ),
            )


def _spectrum(raw: bytes, member: str) -> Spectrum:
    content = scipy.io.loadmat(io.BytesIO(raw), squeeze_me=True)
    wavelength_m = np.asarray(content["wavelengths"], dtype=np.float64)
    power = np.asarray(content["power_matrix"], dtype=np.float64)
    if power.ndim != 2 or power.shape[0] != wavelength_m.size:
        raise ValueError(
            f"{member}: power_matrix shape {power.shape} does not match "
            f"{wavelength_m.size} wavelengths."
        )
    return Spectrum(
        wavelength_nm=wavelength_m * 1e9,
        power=power[:, _THROUGH_CHANNEL],
        power_unit=PowerUnit.DBM,
    )


def _file_creation_time(raw: bytes) -> datetime | None:
    """MAT-file header timestamp (local time of the test station)."""
    match = _HEADER_DATE.search(raw[:128])
    if match is None:
        return None
    text = " ".join(match["date"].decode().split())
    return datetime.strptime(text, "%a %b %d %H:%M:%S %Y")
