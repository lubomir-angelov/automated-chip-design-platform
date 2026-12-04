"""Benchmark suite configuration, read from TOML files in ``benchmarks/``.

A suite is an ordered list of stages. Each stage is one ``photonic-eng``
command with its options; the runner adds ``--registry``, ``--output``,
``--seed`` and ``--workers`` so that every run writes into its own run
directory with the suite's seed.
"""

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from photonic_engineering.verification.specification import Limit

Command = Literal[
    "demo", "ingest-ubc", "analyze", "variability", "layout-ring", "design-ring"
]
ArgValue = str | int | float | bool

REGISTRY_COMMANDS = frozenset({"demo", "ingest-ubc", "analyze", "variability"})
SEEDED_COMMANDS = frozenset({"demo", "analyze", "variability", "design-ring"})
PARALLEL_COMMANDS = frozenset({"demo", "analyze", "variability"})
LAYOUT_COMMANDS = frozenset({"layout-ring", "design-ring"})
_RUNNER_OPTIONS = frozenset({"registry", "output"})


class InputFile(BaseModel):
    """A file a stage reads, verified against its SHA-256 before the stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Stage(BaseModel):
    """One ``photonic-eng`` command of a suite.

    Attributes:
        name: Identifier; also the stage's directory in the run.
        command: The ``photonic-eng`` subcommand.
        description: What the stage shows and where its data comes from;
            printed in the report, so state the data's provenance here.
        args: Command options without leading dashes, e.g.
            ``{"tile-mm": 2, "dispersion": true}``. ``true`` adds a flag,
            ``false`` omits it.
        inputs: Files verified before the stage. ``ingest-ubc`` takes its
            archive from its single input.
        registry: Registry directory; default: one inside the run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    command: Command
    description: str = ""
    args: dict[str, ArgValue] = {}
    inputs: list[InputFile] = []
    registry: Path | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "Stage":
        reserved = _RUNNER_OPTIONS & self.args.keys()
        if reserved:
            raise ValueError(
                f"Stage {self.name!r}: {sorted(reserved)} are set by the "
                "runner, not the suite."
            )
        if self.command == "ingest-ubc" and len(self.inputs) != 1:
            raise ValueError(
                f"Stage {self.name!r}: ingest-ubc needs exactly one input, "
                "the archive."
            )
        if self.registry is not None and self.command not in REGISTRY_COMMANDS:
            raise ValueError(
                f"Stage {self.name!r}: {self.command} takes no registry."
            )
        return self


class Target(Limit):
    """An acceptance target on a metric, named ``<stage>.<metric>``."""

    criterion: str


class Tolerance(BaseModel):
    """Agreement required between two runs' metrics (``math.isclose``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rtol: float = Field(1e-6, ge=0)
    atol: float = Field(1e-9, ge=0)


class BenchmarkSuite(BaseModel):
    """A named, seeded list of stages and the targets they are judged by."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9_-]+$")
    description: str = ""
    seed: int = 0
    workers: int = Field(1, ge=1)
    tolerance: Tolerance = Tolerance()
    stages: list[Stage] = Field(min_length=1)
    targets: list[Target] = []

    @model_validator(mode="after")
    def _references_resolve(self) -> "BenchmarkSuite":
        names = [stage.name for stage in self.stages]
        if len(set(names)) != len(names):
            raise ValueError(f"Stage names repeat: {names}.")
        for target in self.targets:
            stage, _, metric = target.quantity.partition(".")
            if stage not in names or not metric:
                raise ValueError(
                    f"Target {target.criterion!r}: {target.quantity!r} is "
                    "not '<stage>.<metric>' for a stage of this suite."
                )
        return self


def load_suite(path: Path) -> BenchmarkSuite:
    """Reads and validates a suite from a TOML file.

    Raises:
        ValueError: The file is not valid TOML or not a valid suite
            (``pydantic.ValidationError`` is a ``ValueError``).
    """
    with path.open("rb") as file:
        return BenchmarkSuite.model_validate(tomllib.load(file))
