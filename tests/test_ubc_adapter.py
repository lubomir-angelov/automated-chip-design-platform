"""Adapter tests on a synthetic archive with the UBC layout (no real data)."""

import io
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import scipy.io

from photonic_engineering.characterization import ubc_sip_variability
from photonic_engineering.experimental_registry.models import PowerUnit


def _mat_bytes() -> bytes:
    buffer = io.BytesIO()
    wavelength_m = np.linspace(1.5e-6, 1.6e-6, 5)
    power = np.column_stack([np.full(5, -20.0), np.full(5, -100.0)])
    scipy.io.savemat(
        buffer, {"wavelengths": wavelength_m, "power_matrix": power}
    )
    raw = bytearray(buffer.getvalue())
    header = b"MATLAB 5.0 MAT-file, Created on: Sat Sep 21 18:15:42 2013"
    raw[: len(header)] = header
    return bytes(raw)


def _archive(tmp_path: Path, name: str) -> Path:
    path = tmp_path / f"{name}.zip"
    with zipfile.ZipFile(path, "w") as bundle:
        member = f"{name}/outputAlignGC1_Ring_x321.735_y16659.7.mat"
        bundle.writestr(member, _mat_bytes())
        bundle.writestr(f"__MACOSX/{name}/._ignored.mat", b"resource fork")
    return path


def test_reads_spectrum_and_provenance(tmp_path: Path) -> None:
    archive = _archive(tmp_path, "A1-waferS3-1-chip10_1st_run")
    [(spectrum, metadata)] = ubc_sip_variability.read_chip_archive(archive)

    np.testing.assert_allclose(
        spectrum.wavelength_nm, np.linspace(1500, 1600, 5)
    )
    np.testing.assert_array_equal(spectrum.power, -20.0)
    assert spectrum.power_unit is PowerUnit.DBM
    device = metadata.device
    assert (device.wafer, device.die) == ("A1-waferS3-1", "chip10")
    assert (device.x_um, device.y_um) == (321.735, 16659.7)
    assert metadata.process.foundry == "IME A*STAR"
    assert not metadata.process.synthetic
    assert metadata.measured_at == datetime(2013, 9, 21, 18, 15, 42)
    assert metadata.dataset == "ubc-sip-variability/A1-waferS3-1-chip10_1st_run"


def test_rejects_unexpected_archive_name(tmp_path: Path) -> None:
    archive = _archive(tmp_path, "unnamed")
    with pytest.raises(ValueError, match="chip<N>"):
        list(ubc_sip_variability.read_chip_archive(archive))
