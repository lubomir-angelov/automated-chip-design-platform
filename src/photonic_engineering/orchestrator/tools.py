"""Typed tools over the platform's commands (plan step 12).

Each tool has a pydantic input model, whose JSON schema is what an LLM
sees, and returns a JSON-serialisable result. Tools that run a command
run it as a separate ``photonic-eng`` process (as the benchmark runner
does), so layout outputs do not depend on earlier calls, and write under
the toolbox's workspace: the caller never chooses output paths.

Tools work without an LLM: ``Toolbox.call`` takes a tool name and its
arguments, and ``photonic-eng tool`` exposes it on the command line.
"""

import json
import logging
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from photonic_engineering.benchmarks.config import (
    ArgValue,
    Command,
    InputFile,
    Stage,
)
from photonic_engineering.benchmarks.metrics import stage_metrics
from photonic_engineering.benchmarks.runner import run_stage, stage_dir
from photonic_engineering.experimental_registry.registry import (
    MeasurementRegistry,
)

logger = logging.getLogger(__name__)

SPECS_DIR = Path("configs/specs")
SUITES_DIR = Path("benchmarks")
_UBC_DIR = Path("datasets/raw/ubc_sip_variability")
# Archives of lukasc-ubc/SiP-variability (MIT), fabricated by IME A*STAR.
# Same names and hashes as the Makefile's ubc-data / ubc-wafer-data.
UBC_ARCHIVES: dict[str, InputFile] = {
    "chip10": InputFile(
        path=_UBC_DIR / "A1-waferS3-1-chip10_1st_run_TE_in_2_out_1_3.zip",
        sha256="fea99e2229aeb8098e0c83c9f65bcdcc442732cb18fe3dcfb972cc73eea133da",
    ),
    "wafer": InputFile(
        path=_UBC_DIR / "IME_A4_2015_02.zip",
        sha256="6a62e12e804f13de28a0c2f504242f2376b91cb838bf1855d8ae2768f3c0de47",
    ),
}

Approver = Callable[[str, Mapping[str, Any]], bool]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoInput(_Input):
    """No arguments."""


class SpecName(_Input):
    """Selects a specification by file stem."""

    spec: str | None = Field(
        None,
        description="Spec file stem in configs/specs (see list_specs), "
        "e.g. 'ubc_racetrack_check'.",
    )


class IngestInput(_Input):
    """Which UBC archive to register."""

    archive: Literal["chip10", "wafer"] = Field(
        description="chip10: 371 rings on one chip (OFC 2014). wafer: 2074 "
        "racetracks on 34 dies (OE 2017). Both fabricated by IME A*STAR."
    )
    second_run: bool = Field(
        False, description="wafer only: the re-measurement of 4 dies."
    )


class DemoInput(SpecName):
    """Size of a synthetic multi-die dataset."""

    dies: int = Field(6, ge=2, le=20)
    devices_per_die: int = Field(8, ge=1, le=50)


class AnalyzeInput(SpecName):
    """Characterise, calibrate and hold out part of a registered dataset."""

    dataset: str = Field(description="Dataset name from list_datasets.")
    tile_mm: float | None = Field(
        None,
        gt=0,
        description="Hold out spatial tiles of this size (single-die data, "
        "e.g. 2); default holds out whole dies.",
    )
    dispersion: bool = Field(
        True, description="Fit group-index and coupler dispersion."
    )
    usable_band_db: float | None = Field(
        12.0,
        gt=0,
        description="Analyse where the coupler envelope is within this many "
        "dB of its peak; null for the whole sweep.",
    )


class VariabilityInput(SpecName):
    """Cross-device variability of a registered ring dataset."""

    dataset: str = Field(description="Dataset name from list_datasets.")
    repeat_dataset: str | None = Field(
        None, description="A re-measurement of the same devices."
    )
    tile_mm: float = Field(2.0, gt=0)


class LayoutInput(_Input):
    """A CORNERSTONE Si220 ring, in µm."""

    radius_um: float = Field(gt=0)
    gap_um: float = Field(gt=0)
    coupling_length_um: float = Field(4.0, ge=0)
    straight_length_um: float = Field(0.6, ge=0)


class DesignInput(_Input):
    """Yield-maximising ring design for a spec."""

    spec: str = Field(description="Spec file stem in configs/specs.")
    min_radius_um: float = Field(10.0, gt=0)
    max_radius_um: float = Field(30.0, gt=0)
    gap_sigma_nm: float | None = Field(
        None, gt=0, description="Assumed gap std. dev.; default 10 nm."
    )


class BenchmarkInput(_Input):
    """A benchmark suite in benchmarks/."""

    suite: str = Field(description="Suite file stem, e.g. 'demo'.")


@dataclass(frozen=True)
class Tool:
    """A callable tool with its input schema.

    ``needs_approval`` marks tools that process full measured datasets: the
    operator must approve each call (plan ground rules).
    """

    name: str
    description: str
    input_model: type[_Input]
    needs_approval: bool = False


TOOLS = (
    Tool(
        "list_datasets",
        "Datasets in the measurement registry: spectra count, foundry, "
        "whether synthetic.",
        NoInput,
    ),
    Tool("list_specs", "Device specifications in configs/specs.", NoInput),
    Tool(
        "list_suites",
        "Benchmark suites in benchmarks/ with their stages and targets.",
        NoInput,
    ),
    Tool(
        "ingest_ubc",
        "Register a UBC SiP-variability archive (IME A*STAR fabrication, "
        "not CORNERSTONE) in the registry. Idempotent.",
        IngestInput,
        needs_approval=True,
    ),
    Tool(
        "run_synthetic_demo",
        "Generate and analyse a synthetic multi-die ring dataset (not "
        "measurements); held-out dies, optional spec check.",
        DemoInput,
    ),
    Tool(
        "analyze_dataset",
        "Extract resonances, calibrate the ring model with 95 % intervals, "
        "compare calibrated vs nominal on held-out groups, check a spec.",
        AnalyzeInput,
        needs_approval=True,
    ),
    Tool(
        "analyze_variability",
        "Mode assignment, width/height deviations, between/within-die "
        "variance, spatial Gaussian-process model on held-out tiles, "
        "Monte Carlo yield and repeatability.",
        VariabilityInput,
        needs_approval=True,
    ),
    Tool(
        "layout_ring",
        "Write a CORNERSTONE Si220 ring GDS with PDK checks and its compact-"
        "model prediction (cspdk models, not foundry data).",
        LayoutInput,
    ),
    Tool(
        "design_ring",
        "Choose ring radius and gap for maximum yield of a spec under an "
        "assumed fabrication variation, then lay it out and check it.",
        DesignInput,
    ),
    Tool(
        "run_benchmark",
        "Run a benchmark suite: run directory with provenance, acceptance "
        "results and an HTML report.",
        BenchmarkInput,
        needs_approval=True,
    ),
)


class ToolError(ValueError):
    """A call the tool rejects: unknown tool, bad arguments, missing file."""


class Toolbox:
    """Runs tools inside a workspace directory.

    Each command call gets ``<workspace>/calls/<nn>_<tool>/``; the registry
    holds the measured datasets, and synthetic demos use one inside the
    workspace so they never mix with measurements.
    """

    def __init__(
        self, workspace: Path, registry: Path, workers: int = 1, seed: int = 0
    ) -> None:
        """Creates a toolbox writing under ``workspace``."""
        self.workspace = workspace
        self.registry = registry
        self.workers = workers
        self.seed = seed
        self._calls = 0
        self._tools = {tool.name: tool for tool in TOOLS}

    def schemas(self) -> list[dict[str, Any]]:
        """Tool definitions in the OpenAI-compatible ``tools`` format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description
                    + (
                        " Requires operator approval."
                        if tool.needs_approval
                        else ""
                    ),
                    "parameters": tool.input_model.model_json_schema(),
                },
            }
            for tool in TOOLS
        ]

    def call(
        self,
        name: str,
        arguments: str | Mapping[str, Any] | None,
        approve: Approver | None = None,
    ) -> dict[str, Any]:
        """Validates and runs one tool call.

        Args:
            name: Tool name.
            arguments: JSON object, as a string or mapping.
            approve: Asked before a tool that needs approval; ``None``
                denies those tools.

        Returns:
            The tool's result, or ``{"error": ...}`` for a rejected or
            denied call, so an agent can correct itself.
        """
        try:
            tool = self._tools.get(name)
            if tool is None:
                raise ToolError(
                    f"Unknown tool {name!r}; available: {sorted(self._tools)}."
                )
            raw = (
                json.loads(arguments)
                if isinstance(arguments, str)
                else arguments
            )
            params = tool.input_model.model_validate(raw or {})
            if tool.needs_approval and not (
                approve and approve(name, params.model_dump())
            ):
                return {"error": f"The operator did not approve {name}."}
            logger.info("Tool %s %s", name, params.model_dump())
            return getattr(self, f"_{name}")(params)  # type: ignore[no-any-return]
        # ValidationError, JSONDecodeError and ToolError are ValueErrors.
        except (ValueError, OSError) as error:
            return {"error": str(error)}

    def _list_datasets(self, _: NoInput) -> dict[str, Any]:
        registries = [self.registry, self.workspace / "registry"]
        datasets: dict[str, dict[str, Any]] = {}
        for root in registries:
            if not (root / "records").is_dir():
                continue
            counts: Counter[str] = Counter()
            processes: dict[str, set[tuple[str, bool]]] = {}
            for record in MeasurementRegistry(root).records():
                counts[record.dataset] += 1
                processes.setdefault(record.dataset, set()).add(
                    (record.process.foundry, record.process.synthetic)
                )
            for name, count in sorted(counts.items()):
                datasets[name] = {
                    "spectra": count,
                    "foundry": sorted({f for f, _ in processes[name]}),
                    "synthetic": any(s for _, s in processes[name]),
                }
        return {"datasets": datasets}

    def _list_specs(self, _: NoInput) -> dict[str, Any]:
        return {
            "specs": {
                path.stem: json.loads(path.read_text())
                for path in sorted(SPECS_DIR.glob("*.json"))
            }
        }

    def _list_suites(self, _: NoInput) -> dict[str, Any]:
        from photonic_engineering.benchmarks.config import load_suite

        suites = {}
        for path in sorted(SUITES_DIR.glob("*.toml")):
            suite = load_suite(path)
            suites[path.stem] = {
                "description": suite.description,
                "stages": [s.name for s in suite.stages],
                "targets": [t.criterion for t in suite.targets],
            }
        return {"suites": suites}

    def _ingest_ubc(self, params: IngestInput) -> dict[str, Any]:
        if params.second_run and params.archive != "wafer":
            raise ToolError("Only the wafer archive has a second run.")
        args: dict[str, ArgValue] = {"second-run": params.second_run}
        return self._run(
            "ingest-ubc", args, inputs=[UBC_ARCHIVES[params.archive]]
        )

    def _run_synthetic_demo(self, params: DemoInput) -> dict[str, Any]:
        args: dict[str, ArgValue] = {
            "dies": params.dies,
            "devices-per-die": params.devices_per_die,
        }
        return self._run(
            "demo",
            args | _spec_arg(params.spec),
            registry=self.workspace / "registry",
        )

    def _analyze_dataset(self, params: AnalyzeInput) -> dict[str, Any]:
        args: dict[str, ArgValue] = {
            "dataset": params.dataset,
            "dispersion": params.dispersion,
        }
        if params.tile_mm is not None:
            args["tile-mm"] = params.tile_mm
        if params.usable_band_db is not None:
            args["usable-band-db"] = params.usable_band_db
        return self._run(
            "analyze",
            args | _spec_arg(params.spec),
            registry=self._registry_of(params.dataset),
        )

    def _analyze_variability(self, params: VariabilityInput) -> dict[str, Any]:
        args: dict[str, ArgValue] = {
            "dataset": params.dataset,
            "tile-mm": params.tile_mm,
        }
        if params.repeat_dataset is not None:
            args["repeat-dataset"] = params.repeat_dataset
        return self._run(
            "variability",
            args | _spec_arg(params.spec),
            registry=self._registry_of(params.dataset),
        )

    def _layout_ring(self, params: LayoutInput) -> dict[str, Any]:
        args: dict[str, ArgValue] = {
            "radius-um": params.radius_um,
            "gap-um": params.gap_um,
            "coupling-length-um": params.coupling_length_um,
            "straight-length-um": params.straight_length_um,
        }
        return self._run("layout-ring", args)

    def _design_ring(self, params: DesignInput) -> dict[str, Any]:
        args: dict[str, ArgValue] = {
            "min-radius-um": params.min_radius_um,
            "max-radius-um": params.max_radius_um,
        }
        if params.gap_sigma_nm is not None:
            args["gap-sigma-nm"] = params.gap_sigma_nm
        return self._run("design-ring", args | _spec_arg(params.spec))

    def _run_benchmark(self, params: BenchmarkInput) -> dict[str, Any]:
        from photonic_engineering.benchmarks.runner import run_suite

        config = _file_in(SUITES_DIR, params.suite, ".toml")
        result = run_suite(config, self.workspace / "benchmarks")
        return {
            "run_dir": str(result.run_dir),
            "report": str(result.run_dir / "report.html"),
            "stages": {o.name: o.status for o in result.outcomes},
            "acceptance": result.acceptance,
        }

    def _registry_of(self, dataset: str) -> Path:
        """The workspace registry for synthetic demo data, else the main one."""
        if dataset.startswith("synthetic-"):
            return self.workspace / "registry"
        return self.registry

    def _run(
        self,
        command: Command,
        args: dict[str, ArgValue],
        registry: Path | None = None,
        inputs: list[InputFile] | None = None,
    ) -> dict[str, Any]:
        self._calls += 1
        name = f"{self._calls:02d}_{command.replace('-', '_')}"
        if command in ("demo", "ingest-ubc", "analyze", "variability"):
            registry = registry or self.registry
        stage = Stage(
            name=name,
            command=command,
            args=args,
            inputs=inputs or [],
            registry=registry,
        )
        calls = self.workspace / "calls"
        outcome = run_stage(stage, calls, self.seed, self.workers)
        result: dict[str, Any] = {
            "status": outcome.status,
            "detail": outcome.detail,
            "seconds": round(outcome.seconds, 1),
        }
        output = stage_dir(calls, stage)
        if output.is_dir():
            result["output"] = str(output)
            try:
                result["metrics"] = stage_metrics(command, output)
            except (OSError, KeyError, ValueError) as error:
                result["metrics_error"] = str(error)
        if outcome.status != "ok":
            log = calls / "logs" / f"{name}.log"
            if log.exists():  # the last lines say why
                result["log_tail"] = log.read_text().splitlines()[-5:]
        return result


def _spec_arg(spec: str | None) -> dict[str, ArgValue]:
    if spec is None:
        return {}
    return {"spec": str(_file_in(SPECS_DIR, spec, ".json"))}


def _file_in(directory: Path, stem: str, suffix: str) -> Path:
    """``directory/<stem><suffix>``, refusing names that leave ``directory``."""
    path = directory / f"{stem}{suffix}"
    if path.parent != directory or not path.is_file():
        available = sorted(p.stem for p in directory.glob(f"*{suffix}"))
        raise ToolError(f"No {stem!r} in {directory}; available: {available}.")
    return path
