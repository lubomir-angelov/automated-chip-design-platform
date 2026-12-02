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
