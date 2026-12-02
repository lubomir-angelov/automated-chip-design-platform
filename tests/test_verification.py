from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from photonic_engineering.characterization.preprocessing import (
    NormalizedSpectrum,
)
from photonic_engineering.experimental_registry.models import DeviceIdentity
from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
    all_pass_transmission,
    free_spectral_range_nm,
)
from photonic_engineering.verification.holdout import (
    compare_on_holdout,
    holdout_groups,
    population_model,
    split_groups,
)
from photonic_engineering.verification.specification import (
    DeviceSpec,
    Limit,
    check_limits,
    compliance_frame,
)

SPEC = DeviceSpec(
    name="test",
    limits=[
        Limit(quantity="loaded_q", minimum=1e4),
        Limit(quantity="loss_db_per_cm", minimum=0.0, maximum=4.0),
    ],
)


def test_limits_report_pass_fail_and_margins() -> None:
    q, loss = check_limits({"loaded_q": 9e3, "loss_db_per_cm": 3.0}, SPEC)
    assert (q.status, q.margin) == ("fail", -1e3)
    assert (loss.status, loss.margin) == ("pass", 1.0)


def test_missing_or_nan_values_are_not_evaluated() -> None:
    checks = check_limits({"loaded_q": float("nan")}, SPEC)
    assert [c.status for c in checks] == ["not_evaluated", "not_evaluated"]


def test_limit_needs_a_bound() -> None:
    with pytest.raises(ValueError, match="no bound"):
        Limit(quantity="loaded_q")


def test_compliance_requires_every_limit_to_pass() -> None:
    summary = pd.DataFrame(
        {
            "device": ["a", "b", "c"],
            "loaded_q": [2e4, 2e4, np.nan],
            "loss_db_per_cm": [3.0, 5.0, 3.0],
        }
    )
    frame = compliance_frame(summary, SPEC)
    assert frame["compliant"].tolist() == [True, False, False]
    assert frame["loaded_q_status"].tolist()[2] == "not_evaluated"


def _device(die: str, x_um: float, y_um: float) -> DeviceIdentity:
    return DeviceIdentity(
        wafer="W", die=die, device=f"{die}-{x_um}-{y_um}", x_um=x_um, y_um=y_um
    )


def test_spatial_groups_tile_each_die() -> None:
    devices = [
        _device("D0", 100, 100),
        _device("D0", 1900, 100),
        _device("D0", 2100, 100),
        _device("D1", 100, 100),
    ]
    assert holdout_groups(devices, tile_mm=2) == [
        "W/D0/tile_0_0",
        "W/D0/tile_0_0",
        "W/D0/tile_1_0",
        "W/D1/tile_0_0",
    ]
    assert holdout_groups(devices) == ["W/D0"] * 3 + ["W/D1"]


def test_split_keeps_groups_whole_and_is_reproducible() -> None:
    groups = [f"g{i % 7}" for i in range(70)]
    mask = split_groups(groups, test_fraction=0.3, seed=1)
    for group in set(groups):
        members = {
            bool(m) for g, m in zip(groups, mask, strict=True) if g == group
        }
        assert len(members) == 1
    assert np.array_equal(mask, split_groups(groups, test_fraction=0.3, seed=1))
    assert 0 < mask.mean() < 1


def test_split_needs_two_groups() -> None:
    with pytest.raises(ValueError, match="two groups"):
        split_groups(["only"] * 5, test_fraction=0.3, seed=0)


def test_population_n_eff_is_averaged_on_the_mode_order_circle(
    nominal_ring: RingParameters,
) -> None:
    period = 1550 / (nominal_ring.length_um * 1e3)
    # The same physical index seen on two adjacent mode-order branches.
    devices = [
        replace(nominal_ring, n_eff=2.44 + 0.1 * period),
        replace(nominal_ring, n_eff=2.44 - 0.1 * period + period),
    ]
    model = population_model(devices)
    offset = (model.n_eff - 2.44) / period
    assert np.isclose(offset - round(offset), 0.0, atol=1e-9)


def test_calibrated_population_beats_biased_nominal(
    nominal_ring: RingParameters, wavelength_nm: NDArray[np.float64]
) -> None:
    rng = np.random.default_rng(0)
    biased = replace(nominal_ring, n_group=4.25, loss_db_per_cm=5.0)
    devices = [
        replace(biased, n_eff=biased.n_eff + rng.normal(0, 2e-4))
        for _ in range(6)
    ]
    spectra = [
        NormalizedSpectrum(
            wavelength_nm, all_pass_transmission(wavelength_nm, d), "ideal"
        )
        for d in devices[3:]
    ]
    comparisons = {
        c.quantity: c
        for c in compare_on_holdout(
            nominal_ring, population_model(devices[:3]), devices[3:], spectra
        )
    }
    for quantity in ("n_group", "loss_db_per_cm", "loaded_q"):
        assert comparisons[quantity].reduction > 0.9, quantity
    fsr = free_spectral_range_nm(1550, 4.25, nominal_ring.length_um)
    assert comparisons["resonance_detuning_nm"].nominal_error <= fsr / 2
