"""CORNERSTONE 220 nm SOI open PDK (``cspdk.si220``) through GDSFactory.

The PDK is the source of truth for layers, the strip cross-section and its
design-rule minimums; this module reads them instead of restating them.
CORNERSTONE layouts are a design demonstration: no CORNERSTONE-fabricated
measurement data is in this project (the UBC chips were made by IME A*STAR).

Requires the ``layout`` extra (``make install-layout``).
"""

import importlib.metadata
from dataclasses import dataclass
from functools import cache

import gdsfactory as gf
from cspdk.si220 import PDK, tech

# The C-band strip waveguide: the cross-section of the ring cell and of the
# coupling tables behind the PDK's semi-analytical ring-coupler model.
CROSS_SECTION = "strip_cband"


@dataclass(frozen=True)
class PdkInfo:
    """Identity and design-rule minimums of the active PDK.

    Attributes:
        name: GDSFactory PDK name.
        version: Installed ``cspdk`` version.
        gdsfactory_version: Installed ``gdsfactory`` version.
        design_rules: Source the PDK cites for its minimums.
        cross_section: Cross-section name used for rings.
        waveguide_layer: GDS (layer, datatype) of the waveguide core.
        waveguide_width_um: Core width of ``cross_section``.
        min_gap_um: Minimum gap between waveguides.
        min_bend_radius_um: Minimum bend radius of ``cross_section``.
        dbu_um: Database unit (layout grid).
        layers: Every (layer, datatype) the PDK declares, by name.
    """

    name: str
    version: str
    gdsfactory_version: str
    design_rules: str
    cross_section: str
    waveguide_layer: tuple[int, int]
    waveguide_width_um: float
    min_gap_um: float
    min_bend_radius_um: float
    dbu_um: float
    layers: dict[str, tuple[int, int]]


@cache
def activate() -> PdkInfo:
    """Activates ``cspdk.si220`` in GDSFactory and returns its identity."""
    PDK.activate()
    xs = gf.get_cross_section(CROSS_SECTION)
    if xs.radius_min is None:
        raise RuntimeError(
            f"PDK cross-section {CROSS_SECTION} has no radius_min."
        )
    layers = {
        layer.name: (int(layer.layer), int(layer.datatype))
        for layer in tech.LAYER
    }
    return PdkInfo(
        name=PDK.name,
        version=importlib.metadata.version("cspdk"),
        gdsfactory_version=importlib.metadata.version("gdsfactory"),
        design_rules=tech.TECH.design_rules,
        cross_section=CROSS_SECTION,
        waveguide_layer=layers["WG"],
        waveguide_width_um=float(xs.width),
        min_gap_um=float(tech.TECH.gap_min),
        min_bend_radius_um=float(xs.radius_min),
        dbu_um=float(gf.kcl.dbu),
        layers=layers,
    )
