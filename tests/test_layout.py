"""CORNERSTONE ring cell, DRC-style checks and the layout↔model link.

Skipped unless the ``layout`` extra is installed (``make install-layout``).
"""

import dataclasses
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cspdk", reason="needs the layout extra")

import klayout.db as kdb  # noqa: E402

from photonic_engineering.cli import main  # noqa: E402
from photonic_engineering.design.planar_pic.ring import (  # noqa: E402
    RingDesign,
    build_ring,
    validate,
    write_ring_layout,
)
from photonic_engineering.manufacturing.foundry_pdk import (  # noqa: E402
    cornerstone,
    drc,
)
from photonic_engineering.simulation.compact_models import (  # noqa: E402
    cornerstone_ring,
)
from photonic_engineering.simulation.compact_models.ring_resonator import (  # noqa: E402
    all_pass_transmission,
)

DESIGN = RingDesign(radius_um=10.0, gap_um=0.27)


def test_pdk_identity_comes_from_cspdk() -> None:
    pdk = cornerstone.activate()
    assert pdk.name == "cspdk.si220" and pdk.version == "2.1.0"
    assert pdk.waveguide_layer == pdk.layers["WG"]
    assert pdk.min_gap_um > 0 and pdk.min_bend_radius_um > 0


def test_ring_cell_is_deterministic_and_matches_its_design(
    tmp_path: Path,
) -> None:
    first = write_ring_layout(DESIGN, tmp_path / "a")
    second = write_ring_layout(DESIGN, tmp_path / "b")
    assert first.cell_name == second.cell_name
    assert first.gds_path.read_bytes() == second.gds_path.read_bytes()
    assert first.violations == []

    component = build_ring(DESIGN)
    pdk = cornerstone.activate()
    assert sorted(p.name for p in component.ports) == ["o1", "o2"]
    assert all(
        p.width == pdk.waveguide_width_um
        and p.layer == component.kcl.layer(*pdk.waveguide_layer)
        for p in component.ports
    )
    assert component.info["pdk_version"] == pdk.version


def test_manifest_records_pdk_hash_and_checks(tmp_path: Path) -> None:
    layout = write_ring_layout(DESIGN, tmp_path, model={"fsr_nm": 7.7})
    manifest = json.loads(layout.manifest_path.read_text())
    assert manifest["pdk"]["name"] == "cspdk.si220"
    assert manifest["pdk"]["version"] == "2.1.0"
    assert (
        manifest["gds"]["sha256"]
        == hashlib.sha256(layout.gds_path.read_bytes()).hexdigest()
    )
    assert manifest["drc"]["violations"] == []
    assert manifest["design_um"] == dataclasses.asdict(DESIGN)
    assert manifest["model"] == {"fsr_nm": 7.7}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"gap_um": 0.15}, "gap_um=0.15 is below the 0.2 µm minimum"),
        ({"radius_um": 4.0}, "radius_um=4.0 is below the 5.0 µm minimum"),
        ({"coupling_length_um": -1.0}, "coupling_length_um=-1.0 is below"),
        ({"gap_um": 0.2705}, "gap_um=0.2705 is off the 0.001 µm layout grid"),
    ],
)
def test_design_outside_pdk_limits_is_rejected(
    change: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate(dataclasses.replace(DESIGN, **change), cornerstone.activate())


def test_gap_at_the_pdk_minimum_passes_the_space_check(tmp_path: Path) -> None:
    pdk = cornerstone.activate()
    design = dataclasses.replace(DESIGN, gap_um=pdk.min_gap_um)
    assert write_ring_layout(design, tmp_path).violations == []


def test_drc_reports_rule_layer_and_location(tmp_path: Path) -> None:
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    wg = layout.layer(3, 0)
    top.shapes(wg).insert(kdb.Box(0, 0, 450, 5000))
    top.shapes(wg).insert(kdb.Box(600, 0, 1050, 5000))  # 150 nm gap
    top.shapes(layout.layer(77, 0)).insert(kdb.Box(0, 0, 100, 100))
    gds = tmp_path / "bad.gds"
    layout.write(str(gds))

    violations = drc.run_checks(gds, cornerstone.activate())
    space = [v for v in violations if v.rule.startswith("space")]
    assert space and {v.layer for v in space} == {(3, 0)}
    x_min, _, x_max, _ = space[0].bbox_um
    assert x_min == pytest.approx(0.45) and x_max == pytest.approx(0.6)
    assert [v.layer for v in violations if v.rule.startswith("layer")] == [
        (77, 0)
    ]


def test_compact_model_reproduces_the_pdk_circuit_simulation() -> None:
    params = cornerstone_ring.nominal_ring_parameters(DESIGN)
    assert params.length_um == pytest.approx(DESIGN.length_um)
    assert 0.9 < params.self_coupling < 1.0
    assert params.self_coupling_slope_per_nm < 0  # couples more at longer λ

    wavelength_nm = np.arange(1540.0, 1560.0, 0.001)
    sax = cornerstone_ring.sax_through_transmission(DESIGN, wavelength_nm)
    # SAX takes each netlist bend length rounded to 1 nm; with the same
    # length, the analytic model and the circuit solve agree to < 1e-3.
    rounded = DESIGN.length_um + 2 * (
        round(math.pi * DESIGN.radius_um / 2, 3)
        - math.pi * DESIGN.radius_um / 2
    )
    analytic = all_pass_transmission(
        wavelength_nm, dataclasses.replace(params, length_um=rounded)
    )
    assert np.max(np.abs(analytic - sax)) < 1e-3
    # With the exact drawn length, resonances move by about 1 pm.
    exact = all_pass_transmission(wavelength_nm, params)
    shift_nm = float(
        wavelength_nm[np.argmin(exact)] - wavelength_nm[np.argmin(sax)]
    )
    assert abs(shift_nm) <= 2e-3


def test_model_refuses_to_extrapolate_the_coupling_table() -> None:
    with pytest.raises(ValueError, match="radius=300 µm is outside"):
        cornerstone_ring.check_model_domain(
            dataclasses.replace(DESIGN, radius_um=300.0), 1550.0
        )
    with pytest.raises(ValueError, match="wavelength=1.31 µm is outside"):
        cornerstone_ring.check_model_domain(DESIGN, 1310.0)


def test_cli_writes_layout_and_rejects_invalid_gap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(
        [
            "layout-ring",
            "--radius-um", "10",
            "--gap-um", "0.27",
            "--output", str(tmp_path),
        ]
    )  # fmt: skip
    (manifest_path,) = tmp_path.glob("*.json")
    model = json.loads(manifest_path.read_text())["model"]
    assert model["ring_parameters"]["length_um"] == pytest.approx(
        DESIGN.length_um
    )
    assert 7 < model["fsr_nm"] < 8.5
    assert "0 violation(s)" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        main(
            [
                "layout-ring",
                "--radius-um", "10",
                "--gap-um", "0.1",
                "--output", str(tmp_path),
            ]
        )  # fmt: skip
    assert "gap_um=0.1 is below" in capsys.readouterr().err
