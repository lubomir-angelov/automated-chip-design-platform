"""DRC-style checks on a GDS file with KLayout.

``cspdk`` ships no DRC deck, so this covers only rules the PDK states
(minimum waveguide gap) plus a layer-map check. It is not a foundry sign-off:
a clean result means "no violation of these checks", not "DRC clean".
"""

import logging
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import klayout.db as kdb

from photonic_engineering.manufacturing.foundry_pdk.cornerstone import PdkInfo

logger = logging.getLogger(__name__)

# gdsfactory draws this layer where routing failed; it is in the layer map
# but must never appear in a layout.
_ERROR_LAYERS = frozenset({"routing_error_marker"})


@dataclass(frozen=True)
class Violation:
    """One rule violation, located by its bounding box in µm.

    Attributes:
        rule: Rule identifier, e.g. ``WG.space >= 0.2 um``.
        layer: GDS (layer, datatype).
        bbox_um: ``(x_min, y_min, x_max, y_max)`` of the offending geometry.
    """

    rule: str
    layer: tuple[int, int]
    bbox_um: tuple[float, float, float, float]


def check_min_space(
    gds_path: Path, layer: tuple[int, int], min_space_um: float
) -> list[Violation]:
    """Flags edges on ``layer`` closer than ``min_space_um`` to each other.

    Shapes are flattened and merged first, so touching polygons of one
    waveguide do not count as a gap. A gap equal to the minimum passes.
    """
    layout, top = _read(gds_path)
    region = _region(layout, top, layer)
    rule = f"space >= {min_space_um:g} um"
    pairs = region.space_check(round(min_space_um / layout.dbu))
    return [
        Violation(rule, layer, _bbox_um(pair.bbox(), layout.dbu))
        for pair in pairs.each()
    ]


def check_layers(
    gds_path: Path, allowed: Collection[tuple[int, int]]
) -> list[Violation]:
    """Flags every non-empty layer that is not in ``allowed``."""
    layout, top = _read(gds_path)
    violations = []
    for index in layout.layer_indexes():
        info = layout.get_info(index)
        key = (info.layer, info.datatype)
        if key in allowed:
            continue
        region = _region(layout, top, key)
        if not region.is_empty():
            violations.append(
                Violation(
                    "layer declared by PDK",
                    key,
                    _bbox_um(region.bbox(), layout.dbu),
                )
            )
    return violations


def run_checks(gds_path: Path, pdk: PdkInfo) -> list[Violation]:
    """Runs every check this module has for ``pdk`` and logs the outcome."""
    allowed = {
        layer for name, layer in pdk.layers.items() if name not in _ERROR_LAYERS
    }
    violations = check_layers(gds_path, allowed) + check_min_space(
        gds_path, pdk.waveguide_layer, pdk.min_gap_um
    )
    logger.info(
        "DRC on %s: %d violation(s) of %s rules",
        gds_path.name,
        len(violations),
        pdk.name,
    )
    return violations


def _read(gds_path: Path) -> tuple[kdb.Layout, kdb.Cell]:
    layout = kdb.Layout()
    layout.read(str(gds_path))
    tops = layout.top_cells()
    if len(tops) != 1:
        raise ValueError(
            f"{gds_path} has {len(tops)} top cells; expected exactly one."
        )
    return layout, tops[0]


def _region(
    layout: kdb.Layout, top: kdb.Cell, layer: tuple[int, int]
) -> kdb.Region:
    index = layout.find_layer(*layer)
    if index is None:
        return kdb.Region()
    return kdb.Region(top.begin_shapes_rec(index)).merged()


def _bbox_um(box: kdb.Box, dbu: float) -> tuple[float, float, float, float]:
    return (box.left * dbu, box.bottom * dbu, box.right * dbu, box.top * dbu)
