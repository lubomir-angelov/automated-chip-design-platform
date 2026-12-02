import json
from pathlib import Path

import pandas as pd

from photonic_engineering.cli import main


def test_demo_writes_device_holdout_and_compliance_results(
    tmp_path: Path,
) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {"name": "t", "limits": [{"quantity": "loaded_q", "minimum": 1e4}]}
        )
    )
    output = tmp_path / "out"
    main(
        [
            "demo",
            "--registry", str(tmp_path / "registry"),
            "--dies", "3",
            "--devices-per-die", "2",
            "--output", str(output),
            "--spec", str(spec),
        ]
    )  # fmt: skip
    devices = pd.read_parquet(output / "devices.parquet")
    assert len(devices) == 6 and devices["succeeded"].all()
    holdout = json.loads((output / "holdout.json").read_text())
    assert holdout["n_test_groups"] == 1 and holdout["n_train_groups"] == 2
    assert len(pd.read_parquet(output / "compliance.parquet")) == 6


def test_parallel_analysis_matches_serial(tmp_path: Path) -> None:
    from photonic_engineering import pipeline
    from photonic_engineering.cli import register_demo_dataset
    from photonic_engineering.experimental_registry.registry import (
        MeasurementRegistry,
    )

    registry = MeasurementRegistry(tmp_path / "registry")
    dataset = register_demo_dataset(registry, 2, 2, seed=1)
    serial = pipeline.summary_frame(pipeline.analyze_dataset(registry, dataset))
    parallel = pipeline.summary_frame(
        pipeline.analyze_dataset(registry, dataset, workers=2)
    )
    pd.testing.assert_frame_equal(serial, parallel)


def test_a_spectrum_too_short_to_normalise_is_a_device_error(
    tmp_path: Path,
) -> None:
    import numpy as np

    from photonic_engineering import pipeline
    from photonic_engineering.experimental_registry.models import (
        DeviceIdentity,
        MeasurementMetadata,
        PowerUnit,
        ProcessProvenance,
        Spectrum,
    )
    from photonic_engineering.experimental_registry.registry import (
        MeasurementRegistry,
    )

    registry = MeasurementRegistry(tmp_path / "registry")
    registry.register(
        Spectrum(np.arange(4.0) + 1550, np.zeros(4), PowerUnit.DB),
        MeasurementMetadata(
            dataset="d",
            process=ProcessProvenance(
                foundry="synthetic", platform="x", synthetic=True
            ),
            device=DeviceIdentity(wafer="w", die="d", device="dark"),
            nominal_design={
                "length_um": 60.0, "n_eff": 2.4, "n_group": 4.2,
                "loss_db_per_cm": 3.0, "self_coupling": 0.99,
            },
        ),
    )  # fmt: skip
    [analysis] = pipeline.analyze_dataset(registry, "d")
    assert analysis.spectrum is None and not analysis.succeeded
    assert analysis.error is not None and "baseline samples" in analysis.error
