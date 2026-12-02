"""Benchmark metrics: extraction from command outputs, comparison, targets.

Metrics are deterministic results only, so that two runs of the same
config, code and data can be compared value by value. Wall-clock times and
other run facts live in ``run.json``.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from photonic_engineering.benchmarks.config import Target, Tolerance
from photonic_engineering.verification.specification import (
    DeviceSpec,
    LimitCheck,
    check_limits,
)

MetricValue = float | int | str | bool | None
StageMetrics = dict[str, MetricValue]

# Summary columns reported as medians over characterised devices.
_MEDIANS = (
    "loaded_q",
    "extinction_ratio_db",
    "fsr_nm",
    "n_group",
    "loss_db_per_cm",
    "self_coupling",
)
_CI_COLUMNS = (
    "n_group_ci95_halfwidth",
    "loss_db_per_cm_ci95_halfwidth",
    "self_coupling_ci95_halfwidth",
)


def stage_metrics(command: str, output: Path) -> StageMetrics:
    """Reads the metrics of one stage from the files its command wrote.

    Args:
        command: The ``photonic-eng`` subcommand the stage ran.
        output: Directory the command wrote to.

    Returns:
        Flat metrics; empty for commands without outputs (``ingest-ubc``).
    """
    if command in ("demo", "analyze"):
        return _analysis_metrics(output)
    if command == "variability":
        return _variability_metrics(output)
    if command == "layout-ring":
        [manifest] = output.glob("ring_cell_*.json")
        return _layout_metrics(json.loads(manifest.read_text()))
    if command == "design-ring":
        return _design_metrics(
            json.loads((output / "proposal.json").read_text())
        )
    return {}


def _analysis_metrics(output: Path) -> StageMetrics:
    devices = pd.read_parquet(output / "devices.parquet")
    ok = devices[devices["succeeded"]]
    metrics: StageMetrics = {
        "n_devices": len(devices),
        "n_characterised": len(ok),
        "success_rate": len(ok) / len(devices) if len(devices) else None,
    }
    for column in _MEDIANS:
        metrics[f"median.{column}"] = _number(ok[column].median())
    ci = ok[[c for c in _CI_COLUMNS if c in ok.columns]]
    metrics["ci95_finite_fraction"] = (
        _number(np.isfinite(ci.to_numpy(float)).all(axis=1).mean())
        if len(ok) and ci.shape[1] == len(_CI_COLUMNS)
        else None
    )
    holdout = json.loads((output / "holdout.json").read_text())
    for key in (
        "n_train_devices",
        "n_test_devices",
        "n_train_groups",
        "n_test_groups",
    ):
        metrics[f"holdout.{key}"] = holdout[key]
    for comparison in holdout["comparisons"]:
        prefix = f"holdout.{comparison['quantity']}"
        nominal = comparison["nominal_error"]
        calibrated = comparison["calibrated_error"]
        metrics[f"{prefix}.nominal_error"] = _number(nominal)
        metrics[f"{prefix}.calibrated_error"] = _number(calibrated)
        metrics[f"{prefix}.reduction"] = (
            _number(1 - calibrated / nominal) if nominal else None
        )
    compliance_path = output / "compliance.parquet"
    if compliance_path.exists():
        compliance = pd.read_parquet(compliance_path)
        metrics["spec_compliant_devices"] = int(compliance["compliant"].sum())
    return metrics


def _variability_metrics(output: Path) -> StageMetrics:
    report = json.loads((output / "variability.json").read_text())
    metrics: StageMetrics = {
        "mode_cluster_centre_nm": report["mode_cluster_centre_nm"],
    }
    metrics |= _flatten(report["devices"], "devices")
    metrics |= _flatten(report["geometry_core_region_nm"], "geometry")
    for name, components in report["variance_components"].items():
        for key in ("total_sigma", "between_sigma", "within_sigma"):
            metrics[f"variance.{name}.{key}"] = _number(components[key])
    for name in ("lambda_res_nm", "n_group"):
        holdout = report["spatial_holdout"][name]
        for key in (
            "global_mean_error",
            "die_mean_error",
            "gp_error",
            "gp_coverage_95",
            "gp_within_linewidth",
        ):
            metrics[f"spatial.{name}.{key}"] = _number(holdout[key])
        metrics[f"spatial.{name}.length_mm"] = (
            holdout["kernel"]["length_um"] / 1e3
        )
    if "yield_check" in report:
        check = report["yield_check"]
        for key in (
            "predicted_yield",
            "train_observed_yield",
            "observed_yield",
            "observed_std_error",
        ):
            metrics[f"yield.{key}"] = _number(check[key])
    if "repeatability" in report:
        repeat = report["repeatability"]
        metrics["repeatability.n_devices"] = repeat["n_devices"]
        metrics |= _flatten(repeat["sigma"], "repeatability.sigma")
    return metrics


def _layout_metrics(manifest: Mapping[str, Any]) -> StageMetrics:
    model = manifest["model"]
    return {
        "cell": manifest["cell"],
        "pdk": f"{manifest['pdk']['name']} {manifest['pdk']['version']}",
        "gds_sha256": manifest["gds"]["sha256"],
        "drc_violations": len(manifest["drc"]["violations"]),
        "model.fsr_nm": model["fsr_nm"],
        "model.loaded_q": model["loaded_q"],
        "model.extinction_ratio_db": model["extinction_ratio_db"],
        "model.self_coupling": model["ring_parameters"]["self_coupling"],
    }


def _design_metrics(proposal: Mapping[str, Any]) -> StageMetrics:
    metrics: StageMetrics = _flatten(proposal["design"], "design")
    metrics |= {
        "yield_fraction": proposal["yield_fraction"],
        "yield_std_error": proposal["yield_std_error"],
        "converged": proposal["converged"],
        "iterations": proposal["iterations"],
        "parameters_at_bounds": len(proposal["parameters_at_bounds"]),
        "gds_sha256": proposal["layout"]["sha256"],
        "drc_violations": len(proposal["layout"]["drc_violations"]),
    }
    metrics |= _flatten(proposal["nominal_figures"], "nominal")
    return metrics


def _flatten(values: Mapping[str, Any], prefix: str) -> StageMetrics:
    flat: StageMetrics = {}
    for key, value in values.items():
        name = f"{prefix}.{key}"
        if isinstance(value, Mapping):
            flat |= _flatten(value, name)
        elif isinstance(value, float):
            flat[name] = _number(value)
        else:
            flat[name] = value
    return flat


def _number(value: object) -> float | None:
    """A float, or ``None`` for NaN/missing (JSON has no NaN)."""
    if value is None:
        return None
    number = float(value)  # type: ignore[arg-type]  # numpy/pandas scalars
    return None if math.isnan(number) else number


@dataclass(frozen=True)
class MetricDifference:
    """A metric that differs between a reference run and a new run."""

    stage: str
    metric: str
    reference: MetricValue
    value: MetricValue


def compare_metrics(
    reference: Mapping[str, Mapping[str, MetricValue]],
    run: Mapping[str, Mapping[str, MetricValue]],
    tolerance: Tolerance,
) -> list[MetricDifference]:
    """Lists metrics that are missing from one run or disagree.

    Numbers agree within ``math.isclose(rtol, atol)``; everything else must
    be equal. A metric present in only one run is a difference.
    """
    differences = []
    for stage in sorted(reference.keys() | run.keys()):
        old, new = reference.get(stage, {}), run.get(stage, {})
        for metric in sorted(old.keys() | new.keys()):
            a, b = old.get(metric), new.get(metric)
            if (
                metric not in old
                or metric not in new
                or not _agree(a, b, tolerance)
            ):
                differences.append(MetricDifference(stage, metric, a, b))
    return differences


def _agree(a: MetricValue, b: MetricValue, tolerance: Tolerance) -> bool:
    numbers = (int, float)
    if (
        isinstance(a, numbers)
        and isinstance(b, numbers)
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        return math.isclose(
            a, b, rel_tol=tolerance.rtol, abs_tol=tolerance.atol
        )
    return a == b


def evaluate_targets(
    targets: list[Target], metrics: Mapping[str, Mapping[str, MetricValue]]
) -> list[LimitCheck]:
    """Checks each target against its ``<stage>.<metric>`` value.

    A metric that is missing (stage skipped or failed) or not a number is
    ``not_evaluated``.
    """
    values: dict[str, float | None] = {}
    for target in targets:
        stage, _, metric = target.quantity.partition(".")
        value = metrics.get(stage, {}).get(metric)
        if isinstance(value, bool) or not isinstance(value, int | float):
            values[target.quantity] = None
        else:
            values[target.quantity] = float(value)
    return check_limits(values, DeviceSpec(name="targets", limits=targets))
