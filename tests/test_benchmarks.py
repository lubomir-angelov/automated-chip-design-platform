import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from photonic_engineering.benchmarks.config import (
    BenchmarkSuite,
    Target,
    Tolerance,
    load_suite,
)
from photonic_engineering.benchmarks.metrics import (
    StageMetrics,
    compare_metrics,
    evaluate_targets,
)
from photonic_engineering.benchmarks.runner import (
    compare_runs,
    run_suite,
    stage_argv,
)
from photonic_engineering.cli import main

_SPEC = {"name": "t", "limits": [{"quantity": "loaded_q", "minimum": 1e4}]}


def _suite(**changes: object) -> dict[str, object]:
    suite: dict[str, object] = {
        "name": "t",
        "stages": [{"name": "demo", "command": "demo"}],
    }
    return suite | changes


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {
                "stages": [
                    {"name": "a", "command": "demo", "args": {"output": "x"}}
                ]
            },
            "set by the runner",
        ),
        (
            {"stages": [{"name": "a", "command": "ingest-ubc"}]},
            "exactly one input",
        ),
        (
            {"stages": [{"name": "a", "command": "demo"}] * 2},
            "repeat",
        ),
        (
            {
                "targets": [
                    {"criterion": "c", "quantity": "nope.x", "minimum": 1}
                ]
            },
            "not '<stage>.<metric>'",
        ),
        (
            {
                "stages": [
                    {"name": "a", "command": "layout-ring", "registry": "r"}
                ]
            },
            "takes no registry",
        ),
    ],
)
def test_inconsistent_suites_are_rejected(
    change: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        BenchmarkSuite.model_validate(_suite(**change))


def test_shipped_suites_are_valid() -> None:
    root = Path(__file__).parents[1] / "benchmarks"
    suites = sorted(root.glob("*.toml"))
    assert suites
    for path in suites:
        load_suite(path)


def test_stage_argv_adds_runner_options_and_keeps_explicit_ones() -> None:
    suite = BenchmarkSuite.model_validate(
        _suite(
            seed=3,
            workers=4,
            stages=[
                {
                    "name": "a",
                    "command": "analyze",
                    "registry": "reg",
                    "args": {"seed": 7, "dispersion": True, "spec": False},
                }
            ],
        )
    )
    argv = stage_argv(suite.stages[0], Path("run"), suite.seed, suite.workers)
    assert argv == [
        "analyze",
        "--registry", "reg",
        "--output", str(Path("run/stages/a")),
        "--seed", "7",
        "--workers", "4",
        "--dispersion",
    ]  # fmt: skip


def test_metric_comparison_uses_tolerance_and_reports_missing_metrics() -> None:
    tolerance = Tolerance(rtol=1e-6, atol=0)
    reference: dict[str, StageMetrics] = {
        "s": {"x": 1.0, "n": 3, "sha": "a", "nan": None}
    }
    assert not compare_metrics(
        reference,
        {"s": {"x": 1.0 + 1e-9, "n": 3, "sha": "a", "nan": None}},
        tolerance,
    )
    differences = compare_metrics(
        reference, {"s": {"x": 1.01, "n": 3, "sha": "b"}}, tolerance
    )
    assert [d.metric for d in differences] == ["nan", "sha", "x"]


def test_targets_on_missing_or_non_numeric_metrics_are_not_evaluated() -> None:
    targets = [
        Target(criterion="a", quantity="s.x", minimum=0.5),
        Target(criterion="b", quantity="s.x", maximum=0.5),
        Target(criterion="c", quantity="s.sha", minimum=0),
        Target(criterion="d", quantity="gone.x", minimum=0),
    ]
    checks = evaluate_targets(targets, {"s": {"x": 0.7, "sha": "abc"}})
    assert [c.status for c in checks] == [
        "pass",
        "fail",
        "not_evaluated",
        "not_evaluated",
    ]


def _write_suite(tmp_path: Path, archive: Path, sha256: str) -> Path:
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(_SPEC))
    config = tmp_path / "suite.toml"
    config.write_text(
        f"""
name = "small"
seed = 1

[[stages]]
name = "demo"
command = "demo"
args = {{ dies = 3, devices-per-die = 2, spec = "{spec}" }}

[[stages]]
name = "missing"
command = "ingest-ubc"
inputs = [{{ path = "{tmp_path / "absent.zip"}", sha256 = "{"0" * 64}" }}]

[[stages]]
name = "tampered"
command = "ingest-ubc"
inputs = [{{ path = "{archive}", sha256 = "{sha256}" }}]

[[targets]]
criterion = "success"
quantity = "demo.success_rate"
minimum = 0.95

[[targets]]
criterion = "never run"
quantity = "missing.anything"
minimum = 0
"""
    )
    return config


def test_a_suite_run_is_recorded_and_reproduced(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    archive.write_bytes(b"not the archive the suite expects")
    config = _write_suite(tmp_path, archive, "f" * 64)
    runs = tmp_path / "runs"

    first = run_suite(config, runs)
    statuses = {o.name: o.status for o in first.outcomes}
    assert statuses == {
        "demo": "ok",
        "missing": "skipped",
        "tampered": "failed",
    }
    assert [row["status"] for row in first.acceptance] == [
        "pass",
        "not_evaluated",
    ]
    run = json.loads((first.run_dir / "run.json").read_text())
    assert run["code"].keys() == {"git_sha", "git_branch", "dirty"}
    assert run["config"]["suite"]["seed"] == 1
    [dataset] = run["datasets"].values()
    assert dataset["spectra"] == 6 and dataset["synthetic"] == [True]
    assert str(tmp_path / "spec.json") in run["stages"][0]["files"]
    metrics = json.loads((first.run_dir / "metrics.json").read_text())
    assert metrics["demo"]["n_devices"] == 6
    report = (first.run_dir / "report.html").read_text()
    assert "<svg" in report and "IME A*STAR" in report

    second = run_suite(config, runs, reference=first.run_dir)
    assert second.run_dir != first.run_dir
    assert second.differences == []
    assert compare_runs(first.run_dir, second.run_dir) == []


def test_compare_runs_command_fails_on_a_difference(tmp_path: Path) -> None:
    for name, value in (("a", 1.0), ("b", 2.0)):
        run = tmp_path / name
        run.mkdir()
        (run / "metrics.json").write_text(json.dumps({"s": {"x": value}}))
        (run / "run.json").write_text(
            json.dumps({"config": {"suite": {"tolerance": {}}}})
        )
    main(["compare-runs", str(tmp_path / "a"), str(tmp_path / "a")])
    with pytest.raises(SystemExit) as raised:
        main(["compare-runs", str(tmp_path / "a"), str(tmp_path / "b")])
    assert raised.value.code == 1
