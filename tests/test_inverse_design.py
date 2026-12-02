"""Yield-maximising ring design on the CORNERSTONE PDK model.

Skipped unless the ``layout`` extra is installed (``make install-layout``).
Budgets are small so the suite stays fast; ``make design-demo`` runs the
full default.
"""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cspdk", reason="needs the layout extra")

from photonic_engineering.cli import main  # noqa: E402
from photonic_engineering.design.planar_pic.ring import (  # noqa: E402
    RingDesign,
)
from photonic_engineering.optimization import (  # noqa: E402
    inverse_design as opt,
)
from photonic_engineering.simulation.compact_models import (  # noqa: E402
    cornerstone_ring,
)
from photonic_engineering.verification.specification import (  # noqa: E402
    DeviceSpec,
    Limit,
)

SPEC = DeviceSpec(
    name="test-notch",
    limits=[
        Limit(quantity="loaded_q", minimum=15000),
        Limit(quantity="extinction_ratio_db", minimum=10.0),
        Limit(quantity="fsr_nm", minimum=6.0),
    ],
)
BOUNDS = opt.DesignBounds(radius_um=(10.0, 20.0), gap_um=(0.2, 0.8))


def optimize(
    spec: DeviceSpec, bounds: opt.DesignBounds | None = BOUNDS
) -> opt.DesignProposal:
    """Small-budget run with a fixed seed."""
    return opt.optimize_ring(
        spec,
        bounds=bounds,
        seed=3,
        n_samples=64,
        n_verification_samples=400,
        max_iterations=15,
    )


@pytest.fixture(scope="module")
def proposal() -> opt.DesignProposal:
    return optimize(SPEC)


def test_nominal_sample_matches_the_pdk_model_link() -> None:
    design = RingDesign(10.0, 0.3)
    figures = opt.sample_figures(
        design, opt.ProcessVariation(), np.zeros((1, 3))
    )
    params = cornerstone_ring.nominal_ring_parameters(design)
    assert figures["self_coupling"][0] == pytest.approx(params.self_coupling)
    assert figures["loss_db_per_cm"][0] == pytest.approx(params.loss_db_per_cm)


def test_a_narrow_gap_is_more_sensitive_to_gap_error() -> None:
    normals = np.random.default_rng(0).standard_normal((200, 3))
    variation = opt.ProcessVariation(
        loss_sigma_db_per_cm=0.0, n_group_sigma=0.0
    )
    spread = {
        gap: opt.sample_figures(RingDesign(10.0, gap), variation, normals)[
            "self_coupling"
        ].std()
        for gap in (0.2, 0.45)
    }
    assert spread[0.2] > 2 * spread[0.45]


def test_proposal_is_valid_reproducible_and_beats_the_default_ring(
    proposal: opt.DesignProposal,
) -> None:
    d = proposal.design
    assert BOUNDS.radius_um[0] <= d.radius_um <= BOUNDS.radius_um[1]
    assert BOUNDS.gap_um[0] <= d.gap_um <= BOUNDS.gap_um[1]
    assert round(d.gap_um, 3) == d.gap_um  # on the 1 nm grid
    assert all(
        m is not None and m > 0 for m in proposal.nominal_margins.values()
    )
    assert proposal.yield_fraction > 0.9

    # The step 9 default ring (ER ≈ 1.7 dB) fails this spec everywhere.
    verify = np.random.default_rng(4).standard_normal((400, 3))
    baseline = opt.pass_mask(
        opt.sample_figures(RingDesign(10.0, 0.27), proposal.variation, verify),
        SPEC,
    )
    assert baseline.mean() < proposal.yield_fraction

    again = optimize(SPEC)
    assert again.design == d and again.yield_fraction == proposal.yield_fraction

    record = json.loads(json.dumps(proposal.to_dict()))
    for key in ("objective", "stopping_reason", "seed", "bounds", "variation"):
        assert key in record
    assert record["spec"]["name"] == "test-notch"


def test_a_radius_on_its_bound_is_flagged() -> None:
    # Only rings near the 5 µm minimum reach a 13 nm FSR, so the optimum
    # sits on the bound and must be reported as such.
    spec = DeviceSpec(
        name="wide-fsr", limits=[Limit(quantity="fsr_nm", minimum=13.0)]
    )
    bounds = opt.DesignBounds(radius_um=(5.0, 20.0), gap_um=(0.2, 0.8))
    result = optimize(spec, bounds)
    assert result.parameters_at_bounds == ["radius_um"]
    assert result.design.radius_um == pytest.approx(5.0, abs=0.015)


def test_spec_on_a_quantity_the_model_cannot_predict_is_rejected() -> None:
    spec = DeviceSpec(
        name="x", limits=[Limit(quantity="resonance_nm", minimum=1550)]
    )
    with pytest.raises(ValueError, match=r"limits \['resonance_nm'\]"):
        optimize(spec, None)


def test_cli_writes_a_checked_proposal(tmp_path: Path) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(SPEC.model_dump_json())
    main(
        [
            "design-ring",
            "--spec", str(spec_path),
            "--output", str(tmp_path / "out"),
            "--min-radius-um", "10", "--max-radius-um", "20",
            "--samples", "64", "--verification-samples", "400",
            "--max-iterations", "15", "--seed", "3",
        ]
    )  # fmt: skip
    record = json.loads((tmp_path / "out" / "proposal.json").read_text())
    assert record["layout"]["drc_violations"] == []
    gds = tmp_path / "out" / record["layout"]["gds"]
    assert gds.is_file() and record["layout"]["sha256"]
    assert record["design"]["radius_um"] >= 10
