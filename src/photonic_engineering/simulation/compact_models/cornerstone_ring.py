"""Compact-model parameters of a CORNERSTONE ring layout from the PDK models.

Links :class:`~photonic_engineering.design.planar_pic.ring.RingDesign` (what
is drawn) to :class:`RingParameters` (what the analytic model and the
calibration use), through the SAX models that ``cspdk.si220`` ships:

- ``straight``: linear-dispersion strip waveguide (n_eff, n_g, loss).
- ``coupler_ring_coupling_area``: coupling of the ring coupler, interpolated
  from coupled-mode-theory tables over wavelength, gap, radius and coupler
  length. ``cspdk`` states these are semi-analytical and not validated by the
  foundry, so the result is a design prior, not a measurement.

SAX works in µm of wavelength; this module takes and returns nm.
Requires the ``layout`` extra (``make install-layout``).
"""

import math
from functools import cache

import numpy as np
import sax
from cspdk.si220 import PDK
from cspdk.si220.models import couplers
from numpy.typing import ArrayLike, NDArray

from photonic_engineering.design.planar_pic.ring import RingDesign, build_ring
from photonic_engineering.manufacturing.foundry_pdk import cornerstone
from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
)

MODEL_SOURCE = (
    "cspdk.si220 SAX models 'straight' and 'coupler_ring_coupling_area' "
    "(semi-analytical, not foundry-validated)"
)

_UM_PER_NM = 1e-3
_UM_PER_CM = 1e4
# The straight model is linear in wavelength, so these steps are exact; the
# coupling table is piecewise linear on a 5 nm grid.
_PHASE_PROBE_LENGTH_UM = 0.1  # keeps the phase below π: no 2π ambiguity
_DISPERSION_STEP_NM = 1.0
_COUPLING_STEP_NM = 5.0


def nominal_ring_parameters(
    design: RingDesign, center_wavelength_nm: float = 1550.0
) -> RingParameters:
    """Predicts the compact-model parameters of a drawn ring.

    Args:
        design: Layout parameters; checked against the coupling table range.
        center_wavelength_nm: Reference wavelength of the returned
            parameters.

    Returns:
        Parameters with ``length_um`` from the layout, waveguide properties
        and propagation loss from the PDK's strip model, and self-coupling
        with its first-order dispersion from the PDK's coupling table.

    Raises:
        ValueError: The design or wavelength lies outside the table, where
            the model would extrapolate.
    """
    check_model_domain(design, center_wavelength_nm)
    n_eff, n_group, loss_db_per_cm = waveguide_properties(center_wavelength_nm)
    step = _COUPLING_STEP_NM
    t_low, t0, t_high = (
        float(self_coupling(design, center_wavelength_nm + offset)[0])
        for offset in (-step, 0.0, step)
    )
    return RingParameters(
        length_um=design.length_um,
        n_eff=n_eff,
        n_group=n_group,
        loss_db_per_cm=loss_db_per_cm,
        self_coupling=t0,
        center_wavelength_nm=center_wavelength_nm,
        self_coupling_slope_per_nm=(t_high - t_low) / (2 * step),
    )


def model_domain_um() -> dict[str, tuple[float, float]]:
    """Range of the cspdk coupling table: wavelength, gap, radius, length_x.

    All in µm; outside it the coupler model would extrapolate.
    """
    coords = couplers.xarr_racetrack_strip.coords
    return {
        name: (float(coords[name].min()), float(coords[name].max()))
        for name in ("wavelength", "gap", "radius", "length_x")
    }


def check_model_domain(design: RingDesign, wavelength_nm: float) -> None:
    """Raises ValueError if the coupling table does not cover the inputs."""
    domain = model_domain_um()
    values = {
        "wavelength": wavelength_nm * _UM_PER_NM,
        "gap": design.gap_um,
        "radius": design.radius_um,
        "length_x": design.coupling_length_um,
    }
    for name, value in values.items():
        low, high = domain[name]
        if not low <= value <= high:
            raise ValueError(
                f"{name}={value:g} µm is outside the cspdk coupling table "
                f"[{low:g}, {high:g}] µm; the model would extrapolate."
            )


def sax_through_transmission(
    design: RingDesign, wavelength_nm: ArrayLike
) -> NDArray[np.float64]:
    """Through-port power transmission of the cell's netlist, solved by SAX.

    This is the PDK's circuit model of the same layout: an independent check
    of :func:`nominal_ring_parameters` with the analytic model.
    """
    cornerstone.activate()
    netlist = build_ring(design).get_netlist(recursive=True)
    circuit, _ = sax.circuit(netlist, models=PDK.models)
    wl_um = np.asarray(wavelength_nm, dtype=np.float64) * _UM_PER_NM
    through = np.asarray(circuit(wl=wl_um)["o1", "o2"], dtype=np.complex128)
    transmission: NDArray[np.float64] = np.abs(through) ** 2
    return transmission


@cache
def waveguide_properties(wavelength_nm: float) -> tuple[float, float, float]:
    """Returns ``(n_eff, n_group, loss_db_per_cm)`` of the PDK strip model."""
    straight = PDK.models["straight"]
    xs = cornerstone.activate().cross_section

    def n_eff(wl_nm: float) -> float:
        s = straight(
            wl=wl_nm * _UM_PER_NM,
            length=_PHASE_PROBE_LENGTH_UM,
            cross_section=xs,
        )["o1", "o2"]
        phase = float(np.angle(complex(s)))
        return (
            phase * wl_nm * _UM_PER_NM / (2 * math.pi * _PHASE_PROBE_LENGTH_UM)
        )

    step = _DISPERSION_STEP_NM
    n0 = n_eff(wavelength_nm)
    slope = (n_eff(wavelength_nm + step) - n_eff(wavelength_nm - step)) / (
        2 * step
    )
    one_cm = straight(
        wl=wavelength_nm * _UM_PER_NM, length=_UM_PER_CM, cross_section=xs
    )["o1", "o2"]
    loss_db_per_cm = -20 * math.log10(abs(complex(one_cm)))
    return n0, n0 - wavelength_nm * slope, loss_db_per_cm


def self_coupling(
    design: RingDesign,
    wavelength_nm: float,
    gap_um: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Self-coupling ``t = |S14| / sqrt(|S14|² + |S13|²)`` of the coupler.

    Normalising by the total output removes the propagation loss of the
    coupler's straight section, which the ring's ``loss_db_per_cm`` covers.

    Args:
        design: Ring layout; its gap is used unless ``gap_um`` is given.
        wavelength_nm: Wavelength.
        gap_um: Optional gaps to evaluate instead, e.g. as-fabricated
            samples, in one vectorised call.

    Returns:
        A 1-D array, one ``t`` per gap.

    Raises:
        ValueError: A gap lies outside the coupling table.
    """
    gaps = np.atleast_1d(
        np.asarray(design.gap_um if gap_um is None else gap_um, dtype=float)
    )
    low, high = model_domain_um()["gap"]
    if gaps.min() < low or gaps.max() > high:
        raise ValueError(
            f"gap range [{gaps.min():g}, {gaps.max():g}] µm leaves the cspdk "
            f"coupling table [{low:g}, {high:g}] µm."
        )
    s = PDK.models["coupler_ring_coupling_area"](
        wl=wavelength_nm * _UM_PER_NM,
        gap=gaps,
        radius=design.radius_um,
        length_x=design.coupling_length_um,
        cross_section=cornerstone.activate().cross_section,
    )
    through = np.abs(np.asarray(s["o1", "o4"], dtype=np.complex128))
    cross = np.abs(np.asarray(s["o1", "o3"], dtype=np.complex128))
    t: NDArray[np.float64] = through / np.hypot(through, cross)
    return t
