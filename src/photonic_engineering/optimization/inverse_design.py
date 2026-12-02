"""Yield-maximising ring geometry on the CORNERSTONE Si220 PDK.

Chooses ``radius_um`` and ``gap_um`` of a
:class:`~photonic_engineering.design.planar_pic.ring.RingDesign` so that as
many as possible of the fabricated rings meet a :class:`DeviceSpec`.

- **Device model:** the PDK link of step 9
  (``compact_models.cornerstone_ring``), with figures of merit at the
  centre wavelength.
- **Fabrication:** :class:`ProcessVariation`. The coupling of each sampled
  gap error comes from the PDK coupling table, so a narrow, steep coupler is
  penalised. No CORNERSTONE measurements exist in this project, so the
  default spreads are labelled assumptions. The UBC calibration is of an IME
  process with another waveguide width and must not be substituted.
- **Optimiser:** SciPy differential evolution (bounded, derivative-free,
  seeded), on a smoothed yield over fixed samples (common random numbers).
  The reported yield is the hard pass fraction on an independent sample set,
  so it is not biased by the optimisation.

Requires the ``layout`` extra (``make install-layout``).
"""

import dataclasses
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution

from photonic_engineering.design.planar_pic.ring import RingDesign, validate
from photonic_engineering.manufacturing.foundry_pdk import cornerstone
from photonic_engineering.simulation.compact_models import cornerstone_ring
from photonic_engineering.simulation.compact_models.ring_resonator import (
    amplitude_from_loss,
    extinction_ratio_db,
    free_spectral_range_nm,
    loaded_q,
)
from photonic_engineering.verification.specification import (
    DeviceSpec,
    check_limits,
)

logger = logging.getLogger(__name__)

#: Quantities a spec may constrain, all at the centre wavelength.
QUANTITIES = (
    "loaded_q",
    "extinction_ratio_db",
    "fsr_nm",
    "loss_db_per_cm",
    "self_coupling",
)

# Width of the logistic that smooths pass/fail, in relative margin. Small
# enough to approximate the yield, large enough to give the optimiser slope
# inside the 100 %-yield plateau, where it then maximises the margins.
_SMOOTHING = 0.02


@dataclass(frozen=True)
class ProcessVariation:
    """Random fabrication variation, one draw per device.

    Attributes:
        gap_sigma_um: Std. dev. of the as-fabricated coupler gap.
        loss_db_per_cm: Mean propagation loss; ``None`` uses the PDK model.
        loss_sigma_db_per_cm: Std. dev. of the propagation loss.
        n_group_sigma: Std. dev. of the group index.
        source: Where these numbers come from; stored with every result.
    """

    gap_sigma_um: float = 0.01
    loss_db_per_cm: float | None = None
    loss_sigma_db_per_cm: float = 0.5
    n_group_sigma: float = 0.01
    source: str = "illustrative assumption, not CORNERSTONE measurements"


@dataclass(frozen=True)
class DesignBounds:
    """Inclusive search bounds in µm."""

    radius_um: tuple[float, float]
    gap_um: tuple[float, float]


@dataclass(frozen=True)
class DesignProposal:
    """An optimised design and the record needed to reproduce it.

    Attributes:
        design: Proposed layout parameters, on the 1 nm grid and within PDK
            limits.
        spec: Specification optimised for.
        variation: Fabrication model used.
        bounds: Search bounds.
        seed: Seed of the optimiser; the verification samples use
            ``seed + 1``.
        n_samples: Devices sampled per objective evaluation.
        n_verification_samples: Devices sampled for the reported yield.
        objective: Description of the minimised objective.
        objective_value: Final objective value.
        stopping_reason: The optimiser's message.
        converged: Whether the optimiser met its tolerance.
        iterations: Generations run.
        evaluations: Objective evaluations.
        yield_fraction: Pass fraction on the verification samples.
        yield_std_error: Binomial standard error of ``yield_fraction``.
        nominal_figures: Figures of merit without variation.
        nominal_margins: Signed margin per limit without variation.
        parameters_at_bounds: Parameters that ended on a search bound. The
            model has no bend-radiation loss, so a radius on its lower bound
            is where the model, not the device, sets the optimum.
    """

    design: RingDesign
    spec: DeviceSpec
    variation: ProcessVariation
    bounds: DesignBounds
    seed: int
    n_samples: int
    n_verification_samples: int
    objective: str
    objective_value: float
    stopping_reason: str
    converged: bool
    iterations: int
    evaluations: int
    yield_fraction: float
    yield_std_error: float
    nominal_figures: dict[str, float]
    nominal_margins: dict[str, float | None]
    parameters_at_bounds: list[str]

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable record."""
        record = dataclasses.asdict(self)
        record["spec"] = self.spec.model_dump()
        return record


def default_bounds(max_radius_um: float = 30.0) -> DesignBounds:
    """PDK minimums, clipped to the coupling table, up to ``max_radius_um``.

    The gap stays well inside the table so sampled gap errors do too.
    """
    pdk = cornerstone.activate()
    domain = cornerstone_ring.model_domain_um()
    return DesignBounds(
        radius_um=(
            max(pdk.min_bend_radius_um, domain["radius"][0]),
            min(max_radius_um, domain["radius"][1]),
        ),
        gap_um=(max(pdk.min_gap_um, domain["gap"][0]), 0.8),
    )


def sample_figures(
    design: RingDesign,
    variation: ProcessVariation,
    normals: NDArray[np.float64],
    wavelength_nm: float = 1550.0,
) -> dict[str, NDArray[np.float64]]:
    """Figures of merit of fabricated copies of ``design``.

    Args:
        design: Drawn ring.
        variation: Fabrication model.
        normals: Standard normal draws, shape ``(n, 3)``: gap, loss, n_g.
            Rows of zeros give the nominal device.
        wavelength_nm: Wavelength of the figures.

    Returns:
        One array of length ``n`` per name in :data:`QUANTITIES`.
    """
    _, n_group0, pdk_loss = cornerstone_ring.waveguide_properties(wavelength_nm)
    loss0 = (
        pdk_loss
        if variation.loss_db_per_cm is None
        else variation.loss_db_per_cm
    )
    gaps = design.gap_um + variation.gap_sigma_um * normals[:, 0]
    t = cornerstone_ring.self_coupling(design, wavelength_nm, gaps)
    loss = np.abs(loss0 + variation.loss_sigma_db_per_cm * normals[:, 1])
    n_group = n_group0 + variation.n_group_sigma * normals[:, 2]
    rows = []
    for t_i, loss_i, n_group_i in zip(t, loss, n_group, strict=True):
        a = amplitude_from_loss(float(loss_i), design.length_um)
        fsr = free_spectral_range_nm(
            wavelength_nm, float(n_group_i), design.length_um
        )
        rows.append(
            (
                loaded_q(wavelength_nm, fsr, a, float(t_i)),
                extinction_ratio_db(a, float(t_i)),
                fsr,
                float(loss_i),
                float(t_i),
            )
        )
    columns = np.array(rows, dtype=np.float64).T
    return dict(zip(QUANTITIES, columns, strict=True))


def pass_mask(
    figures: Mapping[str, NDArray[np.float64]], spec: DeviceSpec
) -> NDArray[np.bool_]:
    """True for each sampled device that meets every limit of ``spec``."""
    margins = _relative_margins(figures, spec)
    return np.asarray(margins.min(axis=0) >= 0)


def optimize_ring(
    spec: DeviceSpec,
    *,
    variation: ProcessVariation | None = None,
    bounds: DesignBounds | None = None,
    seed: int = 0,
    n_samples: int = 200,
    n_verification_samples: int = 2000,
    max_iterations: int = 60,
    coupling_length_um: float = 4.0,
    straight_length_um: float = 0.6,
) -> DesignProposal:
    """Finds the radius and gap that maximise the yield of ``spec``.

    Deterministic for a given seed and inputs. The result is snapped to the
    layout grid and validated against the PDK before it is returned; write
    and DRC-check its layout with ``design.planar_pic.ring``.

    Raises:
        ValueError: The spec constrains a quantity this model does not
            predict, or the snapped design breaks a PDK limit.
    """
    unknown = {lim.quantity for lim in spec.limits} - set(QUANTITIES)
    if unknown:
        raise ValueError(
            f"Spec {spec.name!r} limits {sorted(unknown)}; the design model "
            f"predicts only {list(QUANTITIES)}."
        )
    variation = variation or ProcessVariation()
    bounds = bounds or default_bounds()

    def make(x: NDArray[np.float64]) -> RingDesign:
        return RingDesign(
            float(x[0]), float(x[1]), coupling_length_um, straight_length_um
        )

    normals = np.random.default_rng(seed).standard_normal((n_samples, 3))
    objective = _soft_yield_loss(spec, variation, normals, make)
    result = differential_evolution(
        objective,
        bounds=[bounds.radius_um, bounds.gap_um],
        seed=seed,
        maxiter=max_iterations,
        popsize=10,
        tol=1e-4,
        polish=False,
        updating="immediate",
        workers=1,
    )
    pdk = cornerstone.activate()
    # Snap to the layout grid; the outer round drops binary float noise.
    design = make(np.round(np.round(result.x / pdk.dbu_um) * pdk.dbu_um, 9))
    validate(design, pdk)

    verify = np.random.default_rng(seed + 1).standard_normal(
        (n_verification_samples, 3)
    )
    passed = pass_mask(sample_figures(design, variation, verify), spec)
    yield_fraction = float(passed.mean())
    nominal = {
        name: float(values[0])
        for name, values in sample_figures(
            design, variation, np.zeros((1, 3))
        ).items()
    }
    logger.info(
        "Ring design for %s: R=%.3f µm, gap=%.3f µm, yield %.3f (%s)",
        spec.name,
        design.radius_um,
        design.gap_um,
        yield_fraction,
        result.message,
    )
    return DesignProposal(
        design=design,
        spec=spec,
        variation=variation,
        bounds=bounds,
        seed=seed,
        n_samples=n_samples,
        n_verification_samples=n_verification_samples,
        objective=(
            "minimise 1 - mean logistic(min relative margin / "
            f"{_SMOOTHING}) over {n_samples} fixed samples"
        ),
        objective_value=float(result.fun),
        stopping_reason=str(result.message),
        converged=bool(result.success),
        iterations=int(result.nit),
        evaluations=int(result.nfev),
        yield_fraction=yield_fraction,
        yield_std_error=math.sqrt(
            yield_fraction * (1 - yield_fraction) / n_verification_samples
        ),
        nominal_figures=nominal,
        nominal_margins={
            check.limit.quantity: check.margin
            for check in check_limits(nominal, spec)
        },
        parameters_at_bounds=_at_bounds(result.x, bounds),
    )


def _at_bounds(x: NDArray[np.float64], bounds: DesignBounds) -> list[str]:
    """Names of parameters within 0.1 % of the span from a bound."""
    names = []
    for name, value in zip(("radius_um", "gap_um"), x, strict=True):
        low, high = getattr(bounds, name)
        tolerance = 1e-3 * (high - low)
        if value - low <= tolerance or high - value <= tolerance:
            names.append(name)
    return names


def _soft_yield_loss(
    spec: DeviceSpec,
    variation: ProcessVariation,
    normals: NDArray[np.float64],
    make: Callable[[NDArray[np.float64]], RingDesign],
) -> Callable[[NDArray[np.float64]], float]:
    def loss(x: NDArray[np.float64]) -> float:
        figures = sample_figures(make(x), variation, normals)
        worst = _relative_margins(figures, spec).min(axis=0)
        with np.errstate(over="ignore"):  # exp(inf) -> inf -> weight 0
            soft = 1 / (1 + np.exp(-worst / _SMOOTHING))
        return float(1 - soft.mean())

    return loss


def _relative_margins(
    figures: Mapping[str, NDArray[np.float64]], spec: DeviceSpec
) -> NDArray[np.float64]:
    """Signed margin per limit and device, relative to the bound's size.

    Shape ``(n_limits, n_devices)``; non-negative where the limit passes.
    """
    rows = []
    for limit in spec.limits:
        value = figures[limit.quantity]
        margins = []
        for bound, sign in ((limit.minimum, 1.0), (limit.maximum, -1.0)):
            if bound is not None:
                scale = abs(bound) or 1.0
                margins.append(sign * (value - bound) / scale)
        rows.append(np.min(margins, axis=0))
    return np.array(rows, dtype=np.float64)
