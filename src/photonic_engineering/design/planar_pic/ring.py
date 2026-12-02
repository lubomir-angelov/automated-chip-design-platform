"""Deterministic all-pass ring cell on the CORNERSTONE Si220 PDK.

The cell wraps ``cspdk``'s ``ring_single``: a ring coupler of straight
length ``coupling_length_um`` at ``gap_um`` from the bus, two circular
90° bends of ``radius_um`` on each side, and vertical straights of
``straight_length_um``. All lengths are in µm on the PDK's 1 nm grid.

Requires the ``layout`` extra (``make install-layout``).
"""

import dataclasses
import hashlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gdsfactory as gf

from photonic_engineering.manufacturing.foundry_pdk import cornerstone, drc

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RingDesign:
    """Layout parameters of a single-bus ring, in µm.

    Attributes:
        radius_um: Bend radius of the ring.
        gap_um: Edge-to-edge gap between bus and ring in the coupler.
        coupling_length_um: Straight length of the coupler (racetrack).
        straight_length_um: Length of each vertical ring straight.
    """

    radius_um: float
    gap_um: float
    coupling_length_um: float = 4.0
    straight_length_um: float = 0.6

    @property
    def length_um(self) -> float:
        """Round-trip length along the waveguide centre line."""
        return (
            2 * math.pi * self.radius_um
            + 2 * self.coupling_length_um
            + 2 * self.straight_length_um
        )


@dataclass(frozen=True)
class RingLayout:
    """A written ring layout and its check results.

    Attributes:
        cell_name: Deterministic cell name, unique per design.
        gds_path: Written GDS file.
        manifest_path: JSON sidecar with design, PDK and check results.
        gds_sha256: SHA-256 of the GDS bytes.
        violations: DRC-style violations; empty when the checks pass.
    """

    cell_name: str
    gds_path: Path
    manifest_path: Path
    gds_sha256: str
    violations: list[drc.Violation]


def validate(design: RingDesign, pdk: cornerstone.PdkInfo) -> None:
    """Checks a design against the PDK's limits and grid.

    Raises:
        ValueError: Names the parameter, its value and the violated rule.
    """
    minimums = {
        "gap_um": (pdk.min_gap_um, pdk.design_rules),
        "radius_um": (
            pdk.min_bend_radius_um,
            f"{pdk.cross_section} minimum bend radius",
        ),
        "coupling_length_um": (0.0, "non-negative length"),
        "straight_length_um": (0.0, "non-negative length"),
    }
    for name, (minimum, rule) in minimums.items():
        value = getattr(design, name)
        if not math.isfinite(value) or value < minimum - 1e-9:
            raise ValueError(
                f"{name}={value} is below the {minimum} µm minimum ({rule}, "
                f"{pdk.name} {pdk.version})."
            )
        if abs(value / pdk.dbu_um - round(value / pdk.dbu_um)) > 1e-6:
            raise ValueError(
                f"{name}={value} is off the {pdk.dbu_um} µm layout grid; "
                "round it so layout and model describe the same device."
            )


# gdsfactory is untyped when the layout extra is absent (core mypy run).
@gf.cell  # type: ignore[untyped-decorator, unused-ignore]
def ring_cell(
    radius_um: float,
    gap_um: float,
    coupling_length_um: float,
    straight_length_um: float,
) -> gf.Component:
    """Ring cell, named after its parameters; ports ``o1`` (in), ``o2``.

    Use :func:`build_ring` instead, which validates the design first.
    """
    pdk = cornerstone.activate()
    component = gf.Component()
    ring = component << gf.get_component(
        "ring_single",
        radius=radius_um,
        gap=gap_um,
        length_x=coupling_length_um,
        length_y=straight_length_um,
        cross_section=pdk.cross_section,
    )
    component.add_ports(ring.ports)
    component.info["pdk"] = pdk.name
    component.info["pdk_version"] = pdk.version
    component.info["length_um"] = RingDesign(
        radius_um, gap_um, coupling_length_um, straight_length_um
    ).length_um
    return component


def build_ring(design: RingDesign) -> gf.Component:
    """Validates ``design`` against the PDK and returns its cell."""
    validate(design, cornerstone.activate())
    return ring_cell(**dataclasses.asdict(design))


def write_ring_layout(
    design: RingDesign,
    output_dir: Path,
    model: dict[str, Any] | None = None,
) -> RingLayout:
    """Writes ``<cell>.gds`` and a ``<cell>.json`` manifest, then checks them.

    The GDS bytes depend only on the design and the pinned tool versions, so
    the SHA-256 in the manifest identifies the layout.

    Args:
        design: Ring parameters.
        output_dir: Created if missing; existing files of the same cell are
            overwritten.
        model: Optional compact-model prediction to store in the manifest.
    """
    pdk = cornerstone.activate()
    component = build_ring(design)
    output_dir.mkdir(parents=True, exist_ok=True)
    gds_path = output_dir / f"{component.name}.gds"
    component.write_gds(gds_path)
    digest = hashlib.sha256(gds_path.read_bytes()).hexdigest()
    violations = drc.run_checks(gds_path, pdk)
    manifest = {
        "cell": component.name,
        "design_um": dataclasses.asdict(design),
        "length_um": design.length_um,
        "pdk": {
            key: value
            for key, value in dataclasses.asdict(pdk).items()
            if key != "layers"
        },
        "gds": {"file": gds_path.name, "sha256": digest},
        "ports": [
            {
                "name": port.name,
                "center_um": list(port.center),
                "orientation_deg": port.orientation,
                "width_um": port.width,
            }
            for port in component.ports
        ],
        "drc": {
            "scope": "PDK minimum WG gap and declared layers only; "
            "not a foundry sign-off",
            "violations": [dataclasses.asdict(v) for v in violations],
        },
        "model": model,
    }
    manifest_path = output_dir / f"{component.name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("Wrote %s (sha256 %s)", gds_path, digest[:12])
    return RingLayout(
        component.name, gds_path, manifest_path, digest, violations
    )
