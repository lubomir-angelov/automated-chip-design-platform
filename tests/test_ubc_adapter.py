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


def _wafer_mat(x_um: float, created: str) -> bytes:
    buffer = io.BytesIO()
    scipy.io.savemat(
        buffer,
        {
            "scandata": {
                "wavelength": np.linspace(1.48e-6, 1.58e-6, 5),
                "power": np.full(5, -20.0),
            },
            "metadata": {"gds_x_coord": x_um, "gds_y_coord": 100.0},
        },
    )
    raw = bytearray(buffer.getvalue())
    header = f"MATLAB 5.0 MAT-file, Created on: {created}".encode()
    raw[:116] = header.ljust(116)
    return bytes(raw)


def test_reads_wafer_runs_separately_and_keeps_the_latest_repeat(
    tmp_path: Path,
) -> None:
    root = ubc_sip_variability.WAFER
    name = "yield_TERing_R12um_g200nm_Lc4_5um"
    path = tmp_path / f"{root}.zip"
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr(
            f"{root}/die2/a/{name}_436.mat",
            _wafer_mat(1.0, "Thu Oct 20 17:07:26 2016"),
        )
        bundle.writestr(  # same device later in the run: this one is kept
            f"{root}/die2/b/{name}_436.mat",
            _wafer_mat(2.0, "Thu Oct 20 17:13:05 2016"),
        )
        bundle.writestr(
            f"{root}/second measurement run/die2/c/{name}_436.mat",
            _wafer_mat(3.0, "Fri Nov  4 17:48:09 2016"),
        )
        bundle.writestr(f"__MACOSX/{root}/die2/a/._{name}_436.mat", b"fork")

    [(spectrum, first)] = ubc_sip_variability.read_wafer_archive(path)
    assert first.dataset == f"ubc-sip-variability/{root}/run1"
    assert first.device.die == "die2" and first.device.device == "racetrack_436"
    assert first.device.x_um == 2.0 and first.device.y_um == 100.0
    assert first.measured_at == datetime(2016, 10, 20, 17, 13, 5)
    assert first.process.foundry == "IME A*STAR"
    np.testing.assert_allclose(spectrum.wavelength_nm[[0, -1]], [1480, 1580])

    [(_, second)] = ubc_sip_variability.read_wafer_archive(
        path, second_run=True
    )
    assert second.dataset.endswith("/run2") and second.device.x_um == 3.0
