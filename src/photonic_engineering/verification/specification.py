"""Device specifications and pass/fail compliance with margins."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

LimitStatus = Literal["pass", "fail", "not_evaluated"]


class Limit(BaseModel):
    """Inclusive bounds on one named quantity, e.g. ``loaded_q >= 1e4``."""

    model_config = ConfigDict(frozen=True)

    quantity: str
    minimum: float | None = None
    maximum: float | None = None
    unit: str = ""

    @model_validator(mode="after")
    def _has_a_bound(self) -> "Limit":
        if self.minimum is None and self.maximum is None:
            raise ValueError(f"Limit on {self.quantity!r} has no bound.")
        return self


class DeviceSpec(BaseModel):
    """A named set of limits a device must meet."""

    model_config = ConfigDict(frozen=True)

    name: str
    limits: list[Limit]


@dataclass(frozen=True)
class LimitCheck:
    """Outcome of one limit.

    ``margin`` is the distance to the nearest bound in the quantity's unit:
    positive inside the limit, negative outside, ``None`` if not evaluated.
    """

    limit: Limit
    value: float | None
    status: LimitStatus
    margin: float | None


def check_limits(
    values: Mapping[str, float | None], spec: DeviceSpec
) -> list[LimitCheck]:
    """Checks measured values against every limit of ``spec``.

    A quantity that is absent or NaN is ``not_evaluated``, not a failure.
    """
    checks = []
    for limit in spec.limits:
        value = values.get(limit.quantity)
        if value is None or math.isnan(value):
            checks.append(LimitCheck(limit, None, "not_evaluated", None))
            continue
        distances = []
        if limit.minimum is not None:
            distances.append(value - limit.minimum)
        if limit.maximum is not None:
            distances.append(limit.maximum - value)
        margin = min(distances)
        status: LimitStatus = "pass" if margin >= 0 else "fail"
        checks.append(LimitCheck(limit, value, status, margin))
    return checks


def compliance_frame(summary: pd.DataFrame, spec: DeviceSpec) -> pd.DataFrame:
    """Per-device status and margin for each limit, plus overall compliance.

    Args:
        summary: One row per device with a ``device`` column and a column
            per specified quantity (see ``pipeline.summary_frame``).
        spec: Specification to check.

    Returns:
        Columns ``device``, ``<quantity>_status``, ``<quantity>_margin`` and
        ``compliant``, which is true only when every limit passed.
    """
    rows = []
    for values in summary.to_dict("records"):
        checks = check_limits(
            {
                limit.quantity: values.get(limit.quantity)
                for limit in spec.limits
            },
            spec,
        )
        row: dict[str, object] = {"device": values["device"]}
        for check in checks:
            row[f"{check.limit.quantity}_status"] = check.status
            row[f"{check.limit.quantity}_margin"] = check.margin
        row["compliant"] = all(check.status == "pass" for check in checks)
        rows.append(row)
    return pd.DataFrame(rows)
