"""Runs a benchmark suite into a self-describing run directory.

Layout of a run directory ``<runs>/<suite>-<UTC time>/``::

    run.json        config, code version, environment, stage outcomes,
                    input and dataset hashes, acceptance results
    metrics.json    deterministic results per stage (compared across runs)
    comparison.json differences from a reference run, if one was given
    report.html     self-contained HTML report
    stages/<name>/  each command's own outputs
    logs/<name>.log each command's console output
    registry/       measurement registry of stages without their own

Each stage runs in its own process, as from the shell. Rerunning the same
config on the same code and data reproduces ``metrics.json`` within the
suite's tolerance (``compare_runs``).
"""

import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import math
import platform
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from photonic_engineering.benchmarks.config import (
    LAYOUT_COMMANDS,
    PARALLEL_COMMANDS,
    REGISTRY_COMMANDS,
    SEEDED_COMMANDS,
    BenchmarkSuite,
    Stage,
    Tolerance,
    load_suite,
)
from photonic_engineering.benchmarks.metrics import (
    MetricDifference,
    StageMetrics,
    compare_metrics,
    evaluate_targets,
    stage_metrics,
)
from photonic_engineering.experimental_registry.registry import (
    MeasurementRegistry,
)

logger = logging.getLogger(__name__)

StageStatus = Literal["ok", "failed", "skipped"]
_PACKAGES = (
    "photonic-engineering",
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "pydantic",
    "gdsfactory",
    "cspdk",
)


@dataclass(frozen=True)
class StageOutcome:
    """What happened to one stage.

    ``files`` maps every file the stage read (verified inputs and file
    arguments such as specs) to its SHA-256.
    """

    name: str
    command: str
    status: StageStatus
    detail: str | None
    seconds: float
    argv: list[str]
    files: dict[str, str]


@dataclass(frozen=True)
class RunResult:
    """A finished run: its directory and what the CLI needs to report."""

    run_dir: Path
    outcomes: list[StageOutcome]
    acceptance: list[dict[str, Any]]
    differences: list[MetricDifference] | None


def run_suite(
    config_path: Path,
    runs_root: Path,
    reference: Path | None = None,
) -> RunResult:
    """Runs every stage of a suite and writes its run directory.

    A stage whose input is missing, or that needs the absent layout extra,
    is skipped; a stage that fails is recorded and the next stage runs.

    Args:
        config_path: Suite TOML file.
        runs_root: Directory that receives the run directory.
        reference: An earlier run directory to compare metrics with.

    Returns:
        The run directory, stage outcomes, acceptance checks and, with a
        reference, the metric differences.
    """
    from photonic_engineering.benchmarks.report import write_report

    suite = load_suite(config_path)
    started = datetime.now(UTC)
    run_dir = _new_run_dir(runs_root, suite.name, started)
    logger.info("Benchmark %s: run directory %s", suite.name, run_dir)

    outcomes = [
        run_stage(stage, run_dir, suite.seed, suite.workers)
        for stage in suite.stages
    ]
    metrics: dict[str, StageMetrics] = {}
    for stage, outcome in zip(suite.stages, outcomes, strict=True):
        if outcome.status == "skipped" or stage.command == "ingest-ubc":
            continue
        try:
            metrics[stage.name] = stage_metrics(
                stage.command, stage_dir(run_dir, stage)
            )
        except (OSError, KeyError, ValueError) as error:
            logger.warning("No metrics for stage %s: %s", stage.name, error)
    checks = evaluate_targets(suite.targets, metrics)
    acceptance = [
        {
            "criterion": target.criterion,
            "metric": target.quantity,
            "minimum": target.minimum,
            "maximum": target.maximum,
            "value": check.value,
            "status": check.status,
        }
        for target, check in zip(suite.targets, checks, strict=True)
    ]

    run_record = {
        "suite": suite.name,
        "description": suite.description,
        "run_id": run_dir.name,
        "started_utc": f"{started:%Y-%m-%d %H:%M:%S}",
        "finished_utc": f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S}",
        "config": {
            "path": str(config_path),
            "sha256": _sha256(config_path),
            "suite": suite.model_dump(mode="json"),
        },
        "code": _code_version(),
        "environment": _environment(),
        "stages": [dataclasses.asdict(outcome) for outcome in outcomes],
        "datasets": _dataset_fingerprints(suite, run_dir),
        "acceptance": acceptance,
    }
    _write_json(run_dir / "run.json", run_record)
    _write_json(run_dir / "metrics.json", metrics)

    differences = None
    if reference is not None:
        differences = compare_runs(reference, run_dir, suite.tolerance)
        _write_json(
            run_dir / "comparison.json",
            {
                "reference": str(reference),
                "tolerance": suite.tolerance.model_dump(),
                "differences": [dataclasses.asdict(d) for d in differences],
            },
        )
    write_report(run_dir)
    return RunResult(run_dir, outcomes, acceptance, differences)


def compare_runs(
    reference: Path, run: Path, tolerance: Tolerance | None = None
) -> list[MetricDifference]:
    """Compares the ``metrics.json`` of two run directories.

    Args:
        reference: The earlier run.
        run: The run to check against it.
        tolerance: Agreement required; default: the run's own suite's.

    Returns:
        Metrics that differ or exist in only one run; empty if the runs
        agree.
    """
    if tolerance is None:
        suite = json.loads((run / "run.json").read_text())["config"]["suite"]
        tolerance = Tolerance.model_validate(suite["tolerance"])
    return compare_metrics(
        json.loads((reference / "metrics.json").read_text()),
        json.loads((run / "metrics.json").read_text()),
        tolerance,
    )


def stage_argv(
    stage: Stage, run_dir: Path, seed: int, workers: int
) -> list[str]:
    """The ``photonic-eng`` arguments that run ``stage`` inside ``run_dir``.

    ``seed`` and ``workers`` apply to commands that take them, unless the
    stage sets them itself.
    """
    argv: list[str] = [stage.command]
    if stage.command == "ingest-ubc":
        argv.append(str(stage.inputs[0].path))
    if stage.command in REGISTRY_COMMANDS:
        argv += ["--registry", str(_registry(stage, run_dir))]
    if stage.command != "ingest-ubc":
        argv += ["--output", str(stage_dir(run_dir, stage))]
    defaults: dict[str, int] = {}
    if stage.command in SEEDED_COMMANDS:
        defaults["seed"] = seed
    if stage.command in PARALLEL_COMMANDS:
        defaults["workers"] = workers
    for key, value in (defaults | stage.args).items():
        if value is True:
            argv.append(f"--{key}")
        elif value is not False:
            argv += [f"--{key}", str(value)]
    return argv


def run_stage(
    stage: Stage, run_dir: Path, seed: int, workers: int
) -> StageOutcome:
    """Runs one stage as a ``photonic-eng`` process inside ``run_dir``.

    Writes the command's outputs to ``stage_dir(run_dir, stage)`` and its
    console output to ``run_dir/logs/<stage>.log``. Never raises for a
    failing command: the outcome records it.
    """
    argv = stage_argv(stage, run_dir, seed, workers)

    def outcome(
        status: StageStatus,
        detail: str | None,
        seconds: float = 0.0,
        files: dict[str, str] | None = None,
    ) -> StageOutcome:
        if status != "ok":
            logger.warning("Stage %s %s: %s", stage.name, status, detail)
        return StageOutcome(
            stage.name, stage.command, status, detail, seconds, argv,
            files or {},
        )  # fmt: skip

    if (
        stage.command in LAYOUT_COMMANDS
        and importlib.util.find_spec("gdsfactory") is None
    ):
        return outcome(
            "skipped", "needs the layout extra (make install-layout)"
        )
    files: dict[str, str] = {}
    for item in stage.inputs:
        if not item.path.is_file():
            return outcome("skipped", f"input {item.path} not found")
        files[str(item.path)] = _sha256(item.path)
        if files[str(item.path)] != item.sha256:
            return outcome(
                "failed", f"SHA-256 of {item.path} differs from the suite's"
            )
    for value in stage.args.values():
        if isinstance(value, str) and Path(value).is_file():
            files[value] = _sha256(Path(value))

    log_path = run_dir / "logs" / f"{stage.name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # A fresh process per stage: gdsfactory keeps process-wide cell state, so
    # in one process a design-ring GDS differs byte-wise after a layout-ring.
    start = time.perf_counter()
    with log_path.open("w") as log:
        returncode = subprocess.run(
            [sys.executable, "-m", "photonic_engineering.cli", *argv],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
    seconds = time.perf_counter() - start
    if returncode:
        return outcome(
            "failed",
            f"exit status {returncode}; see logs/{log_path.name}",
            seconds,
            files,
        )
    return outcome("ok", None, seconds, files)


def _dataset_fingerprints(
    suite: BenchmarkSuite, run_dir: Path
) -> dict[str, dict[str, Any]]:
    """Identity of every dataset the suite analysed, from its registry.

    A dataset's ``sha256`` hashes the sorted SHA-256s of its raw spectra, so
    it changes if any spectrum is added, removed or altered.
    """
    datasets: defaultdict[Path, set[str]] = defaultdict(set)
    for stage in suite.stages:
        if stage.command in REGISTRY_COMMANDS and stage.command != "ingest-ubc":
            names = _analysed_datasets(stage_dir(run_dir, stage))
            datasets[_registry(stage, run_dir)] |= names
    fingerprints = {}
    for root, names in datasets.items():
        by_dataset = defaultdict(list)
        for record in MeasurementRegistry(root).records():
            if record.dataset in names:
                by_dataset[record.dataset].append(record)
        for name in sorted(names):
            records = by_dataset[name]
            digest = hashlib.sha256(
                "\n".join(sorted(r.data_sha256 for r in records)).encode()
            )
            processes = {r.process for r in records}
            fingerprints[name] = {
                "registry": str(root),
                "spectra": len(records),
                "sha256": digest.hexdigest(),
                "foundry": sorted({p.foundry for p in processes}),
                "synthetic": sorted({p.synthetic for p in processes}),
            }
    return fingerprints


def _analysed_datasets(output: Path) -> set[str]:
    names: set[str] = set()
    devices = output / "devices.parquet"
    if devices.exists():
        import pandas as pd

        names |= set(pd.read_parquet(devices, columns=["dataset"])["dataset"])
    variability = output / "variability.json"
    if variability.exists():
        report = json.loads(variability.read_text())
        names.add(report["dataset"])
        if "repeatability" in report:
            names.add(report["repeatability"]["dataset"])
    return names


def _code_version() -> dict[str, Any]:
    """Git commit of the working tree, or ``None`` outside a checkout."""

    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "git_sha": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def _environment() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
    }


def _new_run_dir(runs_root: Path, suite: str, started: datetime) -> Path:
    stem = f"{suite}-{started:%Y%m%dT%H%M%SZ}"
    for index in range(1, 100):
        run_dir = runs_root / (stem if index == 1 else f"{stem}-{index}")
        try:
            run_dir.mkdir(parents=True)
        except FileExistsError:
            continue
        return run_dir
    raise FileExistsError(f"Too many runs named {stem} in {runs_root}.")


def stage_dir(run_dir: Path, stage: Stage) -> Path:
    """Directory that receives a stage's own outputs."""
    return run_dir / "stages" / stage.name


def _registry(stage: Stage, run_dir: Path) -> Path:
    return stage.registry or run_dir / "registry"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, content: Mapping[str, Any]) -> None:
    """Writes strict JSON: NaN and infinities become ``null``."""
    path.write_text(json.dumps(_finite(content), indent=2) + "\n")


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(item) for item in value]
    return value
