"""Cross-device variability: mode assignment, geometry, spatial model, yield.

1. **Consistent mode assignment** (Chrostowski et al., OFC 2014; Lu et al.,
   Opt. Express 25, 9712 (2017)). A ring's resonances repeat every FSR, so
   "the" resonance wavelength of a device is ambiguous once variation
   exceeds the FSR. Width changes move λ_res and n_g along a fixed line,
   ``Δλ = (∂λ/∂w)/(∂n_g/∂w)·Δn_g``. Removing that line gives a
   width-corrected wavelength λ′ that clusters per mode. The cluster centre
   is found from the data (circular mean on the FSR); each device keeps the
   resonance nearest it.
2. **Geometry** (OE 2017, Eq. 4): ``(Δw, Δh)`` from ``(Δn_g, Δλ_res)``
   through the paper's simulated sensitivities, valid for |Δw| ≤ 20 nm and
   |Δh| ≤ 10 nm.
3. **Variance components** between and within dies.
4. **Spatial model**: a Gaussian process on in-die coordinates, validated on
   held-out spatial tiles against chip-wide and die means.
5. **Monte Carlo yield** from spreads fitted on training dies, checked
   against the pass fraction observed on held-out dies.

All quantities here are IME A*STAR measurements of the UBC designs. They
show the method; they are not CORNERSTONE process statistics.
"""

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize

from photonic_engineering.experimental_registry.models import DeviceIdentity
from photonic_engineering.pipeline import DeviceAnalysis
from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
    extinction_ratio_db,
    free_spectral_range_nm,
    loaded_q,
)
from photonic_engineering.verification.holdout import (
    holdout_groups,
    split_groups,
)
from photonic_engineering.verification.specification import (
    DeviceSpec,
    check_limits,
)

logger = logging.getLogger(__name__)

# Devices whose λ′ lies in the outer 20 % of the mode window are the ones
# most likely assigned to a neighbouring mode (OE 2017, Fig. 8(e)).
CORE_REGION = 0.8


@dataclass(frozen=True)
class ReferenceMode:
    """A design's reference resonance and its sensitivity to geometry.

    Attributes:
        wavelength_nm: Nominal resonance wavelength of the reference mode.
        n_group: Nominal group index at that resonance.
        dlambda_dw: ∂λ_res/∂w in nm per nm of width.
        dng_dw: ∂n_g/∂w per nm of width.
        dlambda_dh: ∂λ_res/∂h in nm per nm of height.
        dng_dh: ∂n_g/∂h per nm of height.
        max_abs_dw_nm: Width range over which the linear model was checked.
        max_abs_dh_nm: Height range over which it was checked.
        source: Citation of the numbers.
    """

    wavelength_nm: float
    n_group: float
    dlambda_dw: float
    dng_dw: float
    dlambda_dh: float
    dng_dh: float
    max_abs_dw_nm: float
    max_abs_dh_nm: float
    source: str

    def geometry(
        self,
        delta_n_group: NDArray[np.float64],
        delta_lambda_nm: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Width and height deviations in nm (Eq. 4 of OE 2017)."""
        matrix = np.array(
            [[self.dng_dw, self.dng_dh], [self.dlambda_dw, self.dlambda_dh]]
        )
        dw, dh = np.linalg.solve(
            matrix, np.vstack([delta_n_group, delta_lambda_nm])
        )
        return dw, dh


#: 500 x 220 nm strip racetrack, R = 12 µm, Lc = 4.5 µm, gap 200 nm: the
#: design of both UBC datasets (simulated by the paper's authors).
OE2017_RACETRACK = ReferenceMode(
    wavelength_nm=1544.25,
    n_group=4.1899,
    dlambda_dw=0.585911,
    dng_dw=-0.001650,
    dlambda_dh=1.36330,
    dng_dh=0.001091,
    max_abs_dw_nm=20.0,
    max_abs_dh_nm=10.0,
    source="Z. Lu et al., Opt. Express 25, 9712 (2017), Eqs. 5-8",
)


_OE2017_GEOMETRY = {
    "radius_um": 12.0,
    "coupler_length_um": 4.5,
    "gap_nm": 200.0,
    "width_nm": 500.0,
    "thickness_nm": 220.0,
}


def reference_for(design: Mapping[str, float]) -> ReferenceMode:
    """The reference mode for a nominal design, if one is known.

    Raises:
        ValueError: The design's geometry has no published sensitivities;
            the sensitivities of another geometry would give wrong Δw, Δh.
    """
    mismatched = {
        key: design.get(key)
        for key, value in _OE2017_GEOMETRY.items()
        if design.get(key) is None
        or not math.isclose(float(design[key]), value)
    }
    if mismatched:
        raise ValueError(
            f"No reference mode for this design: {mismatched} differ from "
            f"the OE 2017 racetrack {_OE2017_GEOMETRY}."
        )
    return OE2017_RACETRACK


def mode_frame(
    analyses: Sequence[DeviceAnalysis], reference: ReferenceMode
) -> tuple[pd.DataFrame, float]:
    """Assigns every calibrated device the same mode and its geometry.

    Uses each device's extracted resonance wavelengths and its calibrated
    group index ``n_g(λ) = n_g + (dn_g/dλ)(λ − λ0)``, which is more precise
    than the paper's single-FSR estimate.

    Returns:
        One row per successful device (identity, ``lambda_res_nm``,
        ``n_group``, ``fsr_nm``, ``delta_width_nm``, ``delta_height_nm``,
        ``window_fraction`` = |λ′ − centre| / (FSR/2), ``in_core_region``,
        ``in_validity_range``, calibrated parameters), and the mode
        cluster centre λ′ in nm.

    Raises:
        ValueError: No successful analysis.
    """
    usable = [a for a in analyses if a.succeeded and a.calibration]
    if not usable:
        raise ValueError("No calibrated device to assign modes to.")
    slope = reference.dlambda_dw / reference.dng_dw
    per_device = []
    for analysis in usable:
        assert analysis.calibration is not None  # narrowed by the filter
        params = analysis.calibration.parameters
        lam = np.array([r.wavelength_nm for r in analysis.resonances])
        n_g = params.n_group + params.group_index_slope_per_nm * (
            lam - params.center_wavelength_nm
        )
        corrected = lam - slope * (n_g - reference.n_group)
        fsr = lam**2 / (n_g * params.length_um * 1e3)
        per_device.append((analysis, lam, n_g, corrected, fsr))

    period = float(
        np.median(
            [f[np.argmin(np.abs(c - reference.wavelength_nm))]
             for *_, c, f in per_device]
        )
    )  # fmt: skip
    phases = np.concatenate(
        [2 * np.pi * (c - reference.wavelength_nm) / period
         for *_, c, _ in per_device]
    )  # fmt: skip
    centre = reference.wavelength_nm + float(
        np.angle(np.mean(np.exp(1j * phases))) / (2 * np.pi) * period
    )

    rows = []
    for analysis, lam, n_g, corrected, fsr in per_device:
        k = int(np.argmin(np.abs(corrected - centre)))
        device = analysis.record.device
        assert analysis.calibration is not None
        params = analysis.calibration.parameters
        rows.append(
            {
                "wafer": device.wafer,
                "die": device.die,
                "device": device.device,
                "x_um": device.x_um,
                "y_um": device.y_um,
                "lambda_res_nm": float(lam[k]),
                "n_group": float(n_g[k]),
                "fsr_nm": float(fsr[k]),
                "linewidth_nm": float(lam[k] / analysis.resonances[k].loaded_q),
                "window_fraction": float(
                    2 * abs(corrected[k] - centre) / fsr[k]
                ),
                "loss_db_per_cm": params.loss_db_per_cm,
                "self_coupling": params.self_coupling,
                "n_group_at_center": params.n_group,
            }
        )
    frame = pd.DataFrame(rows)
    dw, dh = reference.geometry(
        frame["n_group"].to_numpy() - reference.n_group,
        frame["lambda_res_nm"].to_numpy() - reference.wavelength_nm,
    )
    frame["delta_width_nm"] = dw
    frame["delta_height_nm"] = dh
    frame["in_core_region"] = frame["window_fraction"] <= CORE_REGION
    frame["in_validity_range"] = (np.abs(dw) <= reference.max_abs_dw_nm) & (
        np.abs(dh) <= reference.max_abs_dh_nm
    )
    logger.info(
        "Mode cluster centre %.3f nm; %d/%d devices in the core region",
        centre,
        int(frame["in_core_region"].sum()),
        len(frame),
    )
    return frame, centre


def variance_components(
    frame: pd.DataFrame, column: str, group: str = "die"
) -> dict[str, float]:
    """Between- and within-group standard deviation (one-way ANOVA).

    The between-group term subtracts the within-group noise carried by
    each group mean, so it estimates true group-to-group spread. It is
    NaN with a single group.
    """
    grouped = frame.groupby(group)[column]
    counts = grouped.count()
    dof = int(counts.sum() - counts.size)
    within_var = float(
        (grouped.var(ddof=1) * (counts - 1)).sum() / dof
    ) if dof > 0 else float("nan")  # fmt: skip
    if counts.size < 2:
        between = float("nan")
    else:
        excess = float(grouped.mean().var(ddof=1)) - within_var / float(
            counts.mean()
        )
        between = math.sqrt(max(excess, 0.0))
    return {
        "total_sigma": float(frame[column].std(ddof=1)),
        "between_sigma": between,
        "within_sigma": math.sqrt(within_var),
        "n_groups": int(counts.size),
    }


def semivariogram(
    frame: pd.DataFrame,
    column: str,
    bin_edges_um: Sequence[float],
    group: str = "die",
) -> list[dict[str, float]]:
    """Mean ``½(v_i − v_j)²`` of device pairs in the same group, by distance.

    Values are taken relative to their group mean. The value of the
    shortest bin is the "nugget": variation between neighbours that no
    spatial interpolation can remove.
    """
    sums = np.zeros(len(bin_edges_um) - 1)
    counts = np.zeros_like(sums)
    for _, members in frame.groupby(group):
        xy = members[["x_um", "y_um"]].to_numpy(dtype=float)
        values = members[column].to_numpy(dtype=float)
        i, j = np.triu_indices(len(values), 1)
        distance = np.hypot(*(xy[i] - xy[j]).T)
        half_sq = 0.5 * (values[i] - values[j]) ** 2
        index = np.digitize(distance, bin_edges_um) - 1
        valid = (index >= 0) & (index < sums.size)
        np.add.at(sums, index[valid], half_sq[valid])
        np.add.at(counts, index[valid], 1)
    return [
        {
            "from_um": float(low),
            "to_um": float(high),
            "pairs": int(n),
            "semivariance": float(s / n) if n else float("nan"),
        }
        for low, high, s, n in zip(
            bin_edges_um[:-1], bin_edges_um[1:], sums, counts, strict=True
        )
    ]


@dataclass(frozen=True)
class KernelHyperparameters:
    """``k(r) = σ_f² exp(−r/ℓ) + σ_n² δ`` with r in µm."""

    signal_sigma: float
    length_um: float
    noise_sigma: float

    def covariance(
        self, a: NDArray[np.float64], b: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Signal covariance between two point sets (no nugget)."""
        covariance: NDArray[np.float64] = self.signal_sigma**2 * np.exp(
            -_distances(a, b) / self.length_um
        )
        return covariance


def fit_hyperparameters(
    fields: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]],
) -> KernelHyperparameters:
    """Maximises the summed log marginal likelihood of several fields.

    Each field (e.g. a die: coordinates and values) has its own constant
    mean but all share one kernel. Pooling keeps a die with few devices from
    fitting a zero nugget and overconfident intervals. Deterministic.

    Raises:
        ValueError: No field has at least three points.
    """
    prepared = [
        (_distances(xy, xy), values - values.mean())
        for xy, values in fields
        if len(values) >= 3
    ]
    if not prepared:
        raise ValueError("Need a field with at least 3 points to fit a GP.")
    variance = float(np.mean(np.concatenate([v for _, v in prepared]) ** 2))
    variance = variance or 1e-12
    span = float(np.median(np.concatenate([d[d > 0] for d, _ in prepared])))

    def negative_log_likelihood(log_theta: NDArray[np.float64]) -> float:
        signal, length, noise = np.exp(log_theta)
        total = 0.0
        for distance, centred in prepared:
            kernel = signal**2 * np.exp(-distance / length)
            kernel[np.diag_indices_from(kernel)] += noise**2
            try:
                chol = np.linalg.cholesky(kernel)
            except np.linalg.LinAlgError:
                return 1e25
            alpha = np.linalg.solve(chol, centred)
            total += 0.5 * float(alpha @ alpha) + float(
                np.log(np.diag(chol)).sum()
            )
        return total

    start = np.log([math.sqrt(variance), span, math.sqrt(variance) / 2])
    result = minimize(
        negative_log_likelihood,
        start,
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000},
    )
    signal, length, noise = np.exp(result.x)
    return KernelHyperparameters(float(signal), float(length), float(noise))


@dataclass(frozen=True)
class GaussianProcess:
    """GP regression on one field with a constant mean and given kernel."""

    xy_um: NDArray[np.float64]
    values: NDArray[np.float64]
    kernel: KernelHyperparameters

    def predict(
        self, xy_um: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Posterior mean and predictive std (including the nugget)."""
        mean0 = float(self.values.mean())
        k_train = self.kernel.covariance(self.xy_um, self.xy_um)
        k_train[np.diag_indices_from(k_train)] += self.kernel.noise_sigma**2
        k_cross = self.kernel.covariance(xy_um, self.xy_um)
        chol = np.linalg.cholesky(k_train)
        weights = np.linalg.solve(chol, k_cross.T)
        alpha = np.linalg.solve(
            chol.T, np.linalg.solve(chol, self.values - mean0)
        )
        mean = mean0 + k_cross @ alpha
        variance = (
            self.kernel.signal_sigma**2
            + self.kernel.noise_sigma**2
            - (weights**2).sum(axis=0)
        )
        return mean, np.sqrt(np.maximum(variance, 0.0))


@dataclass(frozen=True)
class SpatialHoldout:
    """Held-out prediction of one quantity by three models.

    Errors are mean absolute errors on test devices, in the quantity's unit.
    ``gp_coverage_95`` is the fraction of test devices inside the GP's 95 %
    predictive interval (well calibrated: about 0.95). ``kernel`` is shared
    by all dies and fitted on training devices only.
    """

    quantity: str
    n_train: int
    n_test: int
    global_mean_error: float
    die_mean_error: float
    gp_error: float
    gp_coverage_95: float
    gp_within_linewidth: float
    median_linewidth_nm: float
    kernel: KernelHyperparameters


def spatial_holdout(
    frame: pd.DataFrame,
    quantity: str,
    tile_mm: float,
    test_fraction: float,
    seed: int,
) -> SpatialHoldout:
    """Predicts ``quantity`` on held-out tiles from the rest of each die.

    Tiles (``tile_mm`` squares within each die) are wholly train or test.
    Baselines: the mean of all training devices, and the mean of the
    training devices on the same die. The GP is fitted per die on that
    die's training devices.

    Raises:
        ValueError: The split cannot be made (fewer than two tiles).
    """
    identities = [
        DeviceIdentity(wafer=w, die=d, device=v, x_um=x, y_um=y)
        for w, d, v, x, y in frame[
            ["wafer", "die", "device", "x_um", "y_um"]
        ].itertuples(index=False)
    ]
    groups = holdout_groups(identities, tile_mm)
    is_test = split_groups(groups, test_fraction, seed)
    train, test = frame[~is_test], frame[is_test]
    global_mean = float(train[quantity].mean())

    def field(
        rows: pd.DataFrame,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return (
            rows[["x_um", "y_um"]].to_numpy(dtype=float),
            rows[quantity].to_numpy(dtype=float),
        )

    kernel = fit_hyperparameters(
        [field(rows) for _, rows in train.groupby("die")]
    )
    errors: dict[str, list[float]] = {"global": [], "die": [], "gp": []}
    inside, within_linewidth = [], []
    for die, test_die in test.groupby("die"):
        train_die = train[train["die"] == die]
        xy_test, truth = field(test_die)
        errors["global"] += list(np.abs(truth - global_mean))
        if len(train_die) < 3:
            continue
        errors["die"] += list(np.abs(truth - train_die[quantity].mean()))
        mean, std = GaussianProcess(*field(train_die), kernel).predict(xy_test)
        residual = np.abs(truth - mean)
        errors["gp"] += list(residual)
        inside += list(residual <= 1.96 * std)
        within_linewidth += list(
            residual <= test_die["linewidth_nm"].to_numpy(dtype=float)
        )
    return SpatialHoldout(
        quantity=quantity,
        n_train=len(train),
        n_test=len(test),
        global_mean_error=float(np.mean(errors["global"])),
        die_mean_error=float(np.mean(errors["die"]))
        if errors["die"]
        else float("nan"),
        gp_error=float(np.mean(errors["gp"])) if errors["gp"] else float("nan"),
        gp_coverage_95=float(np.mean(inside)) if inside else float("nan"),
        gp_within_linewidth=(
            float(np.mean(within_linewidth))
            if within_linewidth
            else float("nan")
        ),
        median_linewidth_nm=float(frame["linewidth_nm"].median()),
        kernel=kernel,
    )


@dataclass(frozen=True)
class YieldCheck:
    """Monte Carlo yield from training dies vs the held-out observation.

    ``observed_std_error`` is clustered by die (std of per-die pass fractions
    over √dies): most variation is between dies, so a per-device binomial
    error would understate it several-fold. ``train_observed_yield`` is
    the empirical pass fraction of the training devices the model was
    fitted to.
    """

    spec: str
    predicted_yield: float
    train_observed_yield: float
    observed_yield: float
    observed_std_error: float
    n_samples: int
    n_test_devices: int
    n_test_dies: int
    seed: int
    model: str


def monte_carlo_yield(
    frame: pd.DataFrame,
    reference: RingParameters,
    spec: DeviceSpec,
    test_fraction: float,
    seed: int,
    n_samples: int = 20000,
) -> YieldCheck:
    """Predicts a spec's yield on unseen dies from training-die spreads.

    Dies are split into train and test. A multivariate normal of
    (n_g, ln loss, t) is fitted to the training devices (log loss, since
    loss is positive and skewed) and sampled; each sample is a ring with
    ``reference``'s length and wavelength. Its figures of merit at the
    reference wavelength are checked against ``spec``. The observation uses
    the same figures computed from each test device's calibrated parameters.

    Raises:
        ValueError: The spec uses a quantity this check does not compute.
    """
    supported = {"loaded_q", "extinction_ratio_db", "fsr_nm", "loss_db_per_cm"}
    unknown = {lim.quantity for lim in spec.limits} - supported
    if unknown:
        raise ValueError(f"Yield check cannot evaluate {sorted(unknown)}.")
    dies = frame["die"].to_numpy(dtype=str)
    is_test = split_groups(list(dies), test_fraction, seed)
    train, test = frame[~is_test], frame[is_test]

    def sample_matrix(rows: pd.DataFrame) -> NDArray[np.float64]:
        return np.column_stack(
            [
                rows["n_group_at_center"],
                np.log(rows["loss_db_per_cm"]),
                rows["self_coupling"],
            ]
        ).astype(float)

    data = sample_matrix(train)
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(
        data.mean(axis=0), np.cov(data, rowvar=False), size=n_samples
    )

    def passes(rows: NDArray[np.float64]) -> NDArray[np.bool_]:
        out = []
        for n_g, log_loss, t in rows:
            params = replace(
                reference,
                n_group=float(n_g),
                loss_db_per_cm=float(np.exp(log_loss)),
                self_coupling=float(np.clip(t, 0.0, 0.9999)),
            )
            out.append(
                all(
                    c.status == "pass"
                    for c in check_limits(_figures(params), spec)
                )
            )
        return np.array(out)

    observed = passes(sample_matrix(test))
    per_die = pd.Series(observed, index=test["die"].to_numpy()).groupby(level=0)
    die_fractions = per_die.mean()
    return YieldCheck(
        spec=spec.name,
        predicted_yield=float(passes(draws).mean()),
        train_observed_yield=float(passes(data).mean()),
        observed_yield=float(observed.mean()),
        observed_std_error=float(
            die_fractions.std(ddof=1) / math.sqrt(die_fractions.size)
        ),
        n_samples=n_samples,
        n_test_devices=len(test),
        n_test_dies=int(test["die"].nunique()),
        seed=seed,
        model="multivariate normal of (n_g, ln loss, t) over training dies",
    )


def _figures(params: RingParameters) -> dict[str, float]:
    lam0 = params.center_wavelength_nm
    fsr = free_spectral_range_nm(lam0, params.n_group, params.length_um)
    a, t = params.round_trip_amplitude, params.self_coupling
    return {
        "loaded_q": loaded_q(lam0, fsr, a, t),
        "extinction_ratio_db": extinction_ratio_db(a, t),
        "fsr_nm": fsr,
        "loss_db_per_cm": params.loss_db_per_cm,
    }


def _distances(
    a: NDArray[np.float64], b: NDArray[np.float64]
) -> NDArray[np.float64]:
    difference = a[:, None, :] - b[None, :, :]
    distance: NDArray[np.float64] = np.sqrt((difference**2).sum(axis=-1))
    return distance


def repeatability(
    first: Sequence[DeviceAnalysis], second: Sequence[DeviceAnalysis]
) -> dict[str, object]:
    """Compares devices measured in two runs (same wafer, die, device).

    The resonance shift between runs is the median distance from each
    second-run resonance to the nearest first-run one. Its per-die median
    (stage temperature drift) is reported separately and removed before
    the spread is computed, which is then the measurement repeatability.

    Raises:
        ValueError: No device succeeded in both runs.
    """

    def by_device(
        analyses: Sequence[DeviceAnalysis],
    ) -> dict[tuple[str, str, str], DeviceAnalysis]:
        return {
            (
                a.record.device.wafer,
                a.record.device.die,
                a.record.device.device,
            ): a
            for a in analyses
            if a.succeeded
        }

    one, two = by_device(first), by_device(second)
    shared = sorted(one.keys() & two.keys())
    if not shared:
        raise ValueError("No device succeeded in both runs.")
    rows = []
    for key in shared:
        a, b = one[key], two[key]
        assert a.calibration is not None and b.calibration is not None
        lam_a = np.array([r.wavelength_nm for r in a.resonances])
        lam_b = np.array([r.wavelength_nm for r in b.resonances])
        overlap = lam_b[(lam_b > lam_a.min()) & (lam_b < lam_a.max())]
        if overlap.size == 0:
            continue
        nearest = lam_a[np.abs(lam_a[:, None] - overlap).argmin(axis=0)]
        pa, pb = a.calibration.parameters, b.calibration.parameters
        rows.append(
            {
                "die": key[1],
                "shift_nm": float(np.median(nearest - overlap)),
                "n_group": pa.n_group - pb.n_group,
                "loss_db_per_cm": pa.loss_db_per_cm - pb.loss_db_per_cm,
                "self_coupling": pa.self_coupling - pb.self_coupling,
            }
        )
    frame = pd.DataFrame(rows)
    die_offset = frame.groupby("die")["shift_nm"].transform("median")
    return {
        "n_devices": len(frame),
        "die_offset_nm": {
            str(die): float(value)
            for die, value in frame.groupby("die")["shift_nm"].median().items()
        },
        "sigma": {
            "lambda_res_nm": float((frame["shift_nm"] - die_offset).std()),
            "n_group": float(frame["n_group"].std()),
            "loss_db_per_cm": float(frame["loss_db_per_cm"].std()),
            "self_coupling": float(frame["self_coupling"].std()),
        },
    }
