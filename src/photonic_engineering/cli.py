"""Command-line entry point: ``photonic-eng``."""

import argparse
import dataclasses
import json
import logging
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from photonic_engineering import pipeline
from photonic_engineering.characterization import ubc_sip_variability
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
from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
    extinction_ratio_db,
    free_spectral_range_nm,
    loaded_q,
)
from photonic_engineering.simulation.synthetic_measurement import (
    sample_fabricated_ring,
    synthetic_spectrum_db,
)
from photonic_engineering.verification.specification import (
    DeviceSpec,
    compliance_frame,
)

if TYPE_CHECKING:  # the layout extra is optional at run time
    from photonic_engineering.benchmarks.metrics import MetricDifference
    from photonic_engineering.design.planar_pic.ring import RingLayout
    from photonic_engineering.orchestrator.tools import Approver

logger = logging.getLogger(__name__)

_DEMO_DESIGN: dict[str, float] = {
    "radius_um": 10.0,
    "length_um": 2 * np.pi * 10.0,
    "n_eff": 2.44,
    "n_group": 4.2,
    "loss_db_per_cm": 3.0,
    "self_coupling": 0.995,
    "center_wavelength_nm": 1550.0,
}
# Illustrative systematic offset of the synthetic process from design intent.
_DEMO_PROCESS_BIAS: dict[str, float] = {
    "n_eff": 4e-3,
    "n_group": 0.03,
    "loss_db_per_cm": 1.5,
    "self_coupling": -2e-3,
}
_DEMO_DIE_N_EFF_SIGMA = 1e-3


def register_demo_dataset(
    registry: MeasurementRegistry, n_dies: int, devices_per_die: int, seed: int
) -> str:
    """Registers synthetic dies fabricated by a process biased from design.

    Every die shares ``_DEMO_PROCESS_BIAS`` and adds its own ``n_eff``
    offset; devices then scatter around their die.

    Returns:
        The dataset name. All data is synthetic and labelled as such.
    """
    dataset = f"synthetic-demo-seed{seed}"
    process = ProcessProvenance(
        foundry="synthetic", platform="SOI 220 nm", synthetic=True
    )
    nominal = RingParameters.from_design(_DEMO_DESIGN)
    process_mean = replace(
        nominal,
        **{k: getattr(nominal, k) + v for k, v in _DEMO_PROCESS_BIAS.items()},
    )
    rng = np.random.default_rng(seed)
    wavelength_nm = np.arange(1530.0, 1570.0, 0.002)
    for die in range(n_dies):
        die_offset = rng.normal(0, _DEMO_DIE_N_EFF_SIGMA)
        die_mean = replace(process_mean, n_eff=process_mean.n_eff + die_offset)
        for index in range(devices_per_die):
            truth = sample_fabricated_ring(die_mean, rng)
            power = synthetic_spectrum_db(wavelength_nm, truth, rng)
            registry.register(
                Spectrum(wavelength_nm, power, PowerUnit.DB),
                MeasurementMetadata(
                    dataset=dataset,
                    process=process,
                    device=DeviceIdentity(
                        wafer="W0", die=f"D{die}", device=f"ring_{index:02d}"
                    ),
                    polarization="TE",
                    nominal_design=_DEMO_DESIGN,
                ),
            )
    return dataset


def ingest_ubc(
    registry: MeasurementRegistry, archive: Path, second_run: bool = False
) -> str:
    """Registers every spectrum of a UBC archive; returns the dataset.

    Chip archives (OFC 2014) and the ``IME_A4_2015_02`` wafer archive
    (OE 2017) are told apart by name; ``second_run`` selects the wafer's
    re-measurement run.
    """
    if archive.stem == ubc_sip_variability.WAFER:
        rows = ubc_sip_variability.read_wafer_archive(archive, second_run)
    elif second_run:
        raise ValueError(f"{archive.name} has no second measurement run.")
    else:
        rows = ubc_sip_variability.read_chip_archive(archive)
    dataset = ""
    count = 0
    for spectrum, metadata in rows:
        registry.register(spectrum, metadata)
        dataset = metadata.dataset
        count += 1
    print(f"Registered {count} spectra as {dataset!r}.")
    return dataset


def analyze(
    registry: MeasurementRegistry,
    dataset: str,
    output: Path,
    spec_path: Path | None,
    tile_mm: float | None,
    test_fraction: float,
    seed: int,
    fit_dispersion: bool = False,
    workers: int = 1,
    usable_band_db: float | None = None,
) -> None:
    """Characterises a dataset, evaluates held-out groups, checks a spec.

    Writes ``devices.parquet``, ``holdout.json`` and, with a spec,
    ``compliance.parquet`` to ``output``, and prints a summary.
    """
    output.mkdir(parents=True, exist_ok=True)
    analyses = pipeline.analyze_dataset(
        registry, dataset, fit_dispersion, workers, usable_band_db
    )
    summary = pipeline.summary_frame(analyses)
    summary.to_parquet(output / "devices.parquet", index=False)
    succeeded = int(summary["succeeded"].sum())
    print(
        f"{dataset}: {succeeded}/{len(analyses)} devices characterised "
        f"({pipeline.success_rate(analyses):.1%})."
    )
    _print_medians(summary)

    report = pipeline.evaluate_holdout(analyses, test_fraction, seed, tile_mm)
    (output / "holdout.json").write_text(
        json.dumps(
            dataclasses.asdict(report)
            | {
                "test_fraction": test_fraction,
                "seed": seed,
                "tile_mm": tile_mm,
            },
            indent=2,
        )
    )
    print(
        f"\nHeld-out: {report.n_test_devices} devices in "
        f"{report.n_test_groups} groups; model from {report.n_train_devices} "
        f"devices in {report.n_train_groups} groups."
    )
    print(f"{'quantity':<24}{'nominal':>12}{'calibrated':>12}{'reduction':>11}")
    for c in report.comparisons:
        print(
            f"{c.quantity:<24}{c.nominal_error:>12.4g}"
            f"{c.calibrated_error:>12.4g}{c.reduction:>11.1%}"
        )

    if spec_path is not None:
        spec = DeviceSpec.model_validate_json(spec_path.read_text())
        compliance = compliance_frame(summary, spec)
        compliance.to_parquet(output / "compliance.parquet", index=False)
        print(
            f"\nSpec {spec.name!r}: {int(compliance['compliant'].sum())}/"
            f"{len(compliance)} devices compliant."
        )
    print(f"\nResults written to {output}/")


def layout_ring(
    radius_um: float,
    gap_um: float,
    coupling_length_um: float,
    straight_length_um: float,
    output: Path,
) -> "RingLayout":
    """Writes a CORNERSTONE ring GDS and manifest with its model prediction.

    Needs the ``layout`` extra, imported here so other commands work without
    it.

    Returns:
        The written layout and its DRC-style violations.
    """
    from photonic_engineering.design.planar_pic.ring import (
        RingDesign,
        write_ring_layout,
    )
    from photonic_engineering.simulation.compact_models import (
        cornerstone_ring,
    )

    design = RingDesign(
        radius_um, gap_um, coupling_length_um, straight_length_um
    )
    params = cornerstone_ring.nominal_ring_parameters(design)
    fsr_nm = free_spectral_range_nm(
        params.center_wavelength_nm, params.n_group, params.length_um
    )
    a, t = params.round_trip_amplitude, params.self_coupling
    model = {
        "source": cornerstone_ring.MODEL_SOURCE,
        "ring_parameters": dataclasses.asdict(params),
        "fsr_nm": fsr_nm,
        "loaded_q": loaded_q(params.center_wavelength_nm, fsr_nm, a, t),
        "extinction_ratio_db": extinction_ratio_db(a, t),
    }
    layout = write_ring_layout(design, output, model)
    print(f"Wrote {layout.gds_path} and {layout.manifest_path.name}")
    print(f"  sha256 {layout.gds_sha256}")
    print(
        f"  model at {params.center_wavelength_nm:g} nm: FSR {fsr_nm:.3f} nm, "
        f"Q {model['loaded_q']:.4g}, ER {model['extinction_ratio_db']:.2f} dB, "
        f"t {t:.4f}"
    )
    for violation in layout.violations:
        print(
            f"  DRC {violation.rule} on {violation.layer} at "
            f"{violation.bbox_um} µm"
        )
    print(f"  DRC-style checks: {len(layout.violations)} violation(s)")
    return layout


def design_ring(
    spec_path: Path,
    output: Path,
    gap_sigma_um: float | None,
    loss_db_per_cm: float | None,
    radius_bounds_um: tuple[float, float],
    seed: int,
    n_samples: int,
    n_verification_samples: int,
    max_iterations: int,
) -> int:
    """Optimises a ring for a spec, then writes and checks its layout.

    Writes ``proposal.json`` and the layout of the proposed design to
    ``output``.

    Args:
        spec_path: JSON ``DeviceSpec``.
        output: Directory for the proposal and layout.
        gap_sigma_um: Assumed gap std. dev.; ``None`` keeps the default.
        loss_db_per_cm: Mean loss; ``None`` uses the PDK model.
        radius_bounds_um: Search range of the radius.
        seed: Optimiser seed; verification uses ``seed + 1``.
        n_samples: Devices per objective evaluation.
        n_verification_samples: Devices for the reported yield.
        max_iterations: Differential-evolution generations.

    Returns:
        The number of DRC-style violations of the proposed layout.
    """
    from photonic_engineering.optimization import inverse_design

    spec = DeviceSpec.model_validate_json(spec_path.read_text())
    variation = inverse_design.ProcessVariation(loss_db_per_cm=loss_db_per_cm)
    if gap_sigma_um is not None:
        variation = dataclasses.replace(variation, gap_sigma_um=gap_sigma_um)
    bounds = dataclasses.replace(
        inverse_design.default_bounds(), radius_um=radius_bounds_um
    )
    proposal = inverse_design.optimize_ring(
        spec,
        variation=variation,
        bounds=bounds,
        seed=seed,
        n_samples=n_samples,
        n_verification_samples=n_verification_samples,
        max_iterations=max_iterations,
    )
    d = proposal.design
    print(
        f"Spec {spec.name!r}: R = {d.radius_um:g} µm, gap = {d.gap_um:g} µm; "
        f"yield {proposal.yield_fraction:.1%} ± "
        f"{proposal.yield_std_error:.1%} on {n_verification_samples} "
        f"independent samples ({proposal.stopping_reason})"
    )
    if proposal.parameters_at_bounds:
        print(
            f"  WARNING: {proposal.parameters_at_bounds} on a search bound; "
            "the model, not the device, limits the optimum there."
        )
    layout = layout_ring(
        d.radius_um,
        d.gap_um,
        d.coupling_length_um,
        d.straight_length_um,
        output,
    )
    record = proposal.to_dict() | {
        "layout": {
            "cell": layout.cell_name,
            "gds": layout.gds_path.name,
            "sha256": layout.gds_sha256,
            "drc_violations": [
                dataclasses.asdict(v) for v in layout.violations
            ],
        }
    }
    (output / "proposal.json").write_text(json.dumps(record, indent=2) + "\n")
    return len(layout.violations)


def variability(
    registry: MeasurementRegistry,
    dataset: str,
    output: Path,
    tile_mm: float,
    test_fraction: float,
    seed: int,
    usable_band_db: float | None,
    workers: int,
    spec_path: Path | None,
    repeat_dataset: str | None,
) -> None:
    """Cross-device variability of a ring dataset (plan step 8).

    Writes ``modes.parquet`` (one row per device: assigned resonance,
    Δw, Δh) and ``variability.json`` (variance components, semivariogram,
    held-out spatial prediction, optional yield check and repeatability).
    """
    from photonic_engineering.optimization import variability as var

    output.mkdir(parents=True, exist_ok=True)
    analyses = pipeline.analyze_dataset(
        registry, dataset, True, workers, usable_band_db
    )
    nominal = analyses[0].record.nominal_design
    reference = var.reference_for(nominal)
    frame, centre = var.mode_frame(analyses, reference)
    frame.to_parquet(output / "modes.parquet", index=False)
    core = frame[frame["in_core_region"]]
    columns = ["lambda_res_nm", "n_group", "delta_width_nm", "delta_height_nm"]
    report: dict[str, object] = {
        "dataset": dataset,
        "usable_band_db": usable_band_db,
        "reference": dataclasses.asdict(reference),
        "mode_cluster_centre_nm": centre,
        "devices": {
            "analysed": len(analyses),
            "assigned": len(frame),
            "core_region": len(core),
            "in_validity_range": int(frame["in_validity_range"].sum()),
        },
        "geometry_core_region_nm": {
            name: {
                "mean": float(core[name].mean()),
                "std": float(core[name].std()),
            }
            for name in ("delta_width_nm", "delta_height_nm")
        },
        "variance_components": {
            name: var.variance_components(frame, name) for name in columns
        },
        "semivariogram_lambda_res_nm2": var.semivariogram(
            frame,
            "lambda_res_nm",
            [0, 100, 250, 500, 1000, 2000, 4000, 8000, 20000],
        ),
        "spatial_holdout": {
            name: dataclasses.asdict(
                var.spatial_holdout(frame, name, tile_mm, test_fraction, seed)
            )
            for name in ("lambda_res_nm", "n_group")
        }
        | {"tile_mm": tile_mm, "test_fraction": test_fraction, "seed": seed},
    }
    if spec_path is not None and frame["die"].nunique() >= 2:
        spec = DeviceSpec.model_validate_json(spec_path.read_text())
        report["yield_check"] = dataclasses.asdict(
            var.monte_carlo_yield(
                frame, analyses[0].nominal, spec, test_fraction, seed
            )
        )
    if repeat_dataset is not None:
        repeat = pipeline.analyze_dataset(
            registry, repeat_dataset, True, workers, usable_band_db
        )
        report["repeatability"] = var.repeatability(analyses, repeat) | {
            "dataset": repeat_dataset
        }
    (output / "variability.json").write_text(
        json.dumps(report, indent=2, default=float) + "\n"
    )
    _print_variability(report)
    print(f"\nResults written to {output}/")


def _print_variability(report: dict[str, object]) -> None:
    devices = report["devices"]
    geometry = report["geometry_core_region_nm"]
    assert isinstance(devices, dict) and isinstance(geometry, dict)
    print(
        f"{report['dataset']}: {devices['assigned']}/{devices['analysed']} "
        f"devices assigned to the mode at "
        f"{report['mode_cluster_centre_nm']:.3f} nm "
        f"({devices['core_region']} in the core region, "
        f"{devices['in_validity_range']} inside the linear model's range)."
    )
    for name, stats in geometry.items():
        print(f"  {name:<18} {stats['mean']:8.3f} ± {stats['std']:.3f}")
    components = report["variance_components"]
    assert isinstance(components, dict)
    print(
        f"\n{'quantity':<18}{'total σ':>10}{'between-die':>13}{'within-die':>12}"
    )
    for name, c in components.items():
        print(
            f"{name:<18}{c['total_sigma']:>10.4g}{c['between_sigma']:>13.4g}"
            f"{c['within_sigma']:>12.4g}"
        )
    holdout = report["spatial_holdout"]
    assert isinstance(holdout, dict)
    print(f"\nHeld-out tiles ({holdout['tile_mm']} mm), mean absolute error:")
    print(
        f"{'quantity':<16}{'global':>10}{'die mean':>10}{'GP':>10}{'GP 95% cov.':>13}{'ℓ (mm)':>9}"
    )
    for name in ("lambda_res_nm", "n_group"):
        h = holdout[name]
        print(
            f"{name:<16}{h['global_mean_error']:>10.4g}{h['die_mean_error']:>10.4g}"
            f"{h['gp_error']:>10.4g}{h['gp_coverage_95']:>13.3f}"
            f"{h['kernel']['length_um'] / 1e3:>9.2f}"
        )
    if "yield_check" in report:
        y = report["yield_check"]
        assert isinstance(y, dict)
        print(
            f"\nYield of {y['spec']!r} on {y['n_test_dies']} held-out dies: "
            f"predicted {y['predicted_yield']:.1%} (training dies observed "
            f"{y['train_observed_yield']:.1%}), held-out observed "
            f"{y['observed_yield']:.1%} ± {y['observed_std_error']:.1%} "
            "(die-clustered)"
        )
    if "repeatability" in report:
        r = report["repeatability"]
        assert isinstance(r, dict)
        print(
            f"\nRepeatability ({r['n_devices']} devices, {r['dataset']}): "
            + ", ".join(f"σ {k} {v:.3g}" for k, v in r["sigma"].items())
        )


def benchmark(
    config: Path, runs_dir: Path, reports_dir: Path, reference: Path | None
) -> int:
    """Runs a benchmark suite and prints its outcome (plan step 11).

    Writes a run directory under ``runs_dir`` and copies its HTML report to
    ``reports_dir/<run id>.html``.

    Returns:
        The number of failed stages, failed targets and, with a reference
        run, differing metrics.
    """
    from photonic_engineering.benchmarks.runner import run_suite

    result = run_suite(config, runs_dir, reference)
    for outcome in result.outcomes:
        detail = f"  {outcome.detail}" if outcome.detail else ""
        print(
            f"{outcome.name:<24}{outcome.status:<9}"
            f"{outcome.seconds:>8.1f} s{detail}"
        )
    print()
    for row in result.acceptance:
        value = "n/a" if row["value"] is None else f"{row['value']:.4g}"
        print(
            f"{row['status']:<14}{row['criterion']} ({row['metric']} = {value})"
        )
    failures = sum(o.status == "failed" for o in result.outcomes)
    failures += sum(bool(row["status"] == "fail") for row in result.acceptance)
    if result.differences is not None:
        _print_differences(result.differences)
        failures += len(result.differences)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report = reports_dir / f"{result.run_dir.name}.html"
    report.write_bytes((result.run_dir / "report.html").read_bytes())
    print(f"\nRun directory {result.run_dir}/, report {report}")
    return failures


def compare_runs(
    reference: Path, run: Path, rtol: float | None, atol: float | None
) -> int:
    """Prints the metrics that differ between two runs; returns their count."""
    from photonic_engineering.benchmarks.config import Tolerance
    from photonic_engineering.benchmarks.runner import compare_runs as compare

    tolerance = None
    if rtol is not None or atol is not None:
        tolerance = Tolerance.model_validate(
            {
                key: value
                for key, value in (("rtol", rtol), ("atol", atol))
                if value is not None
            }
        )
    differences = compare(reference, run, tolerance)
    _print_differences(differences)
    return len(differences)


def _approver(approve_all: bool) -> "Approver":
    """Approves everything, or asks on an interactive terminal; else denies."""
    import sys

    def approve(name: str, arguments: Mapping[str, object]) -> bool:
        if approve_all:
            return True
        if not sys.stdin.isatty():
            print(f"Denied {name}: needs approval (rerun with --approve-all).")
            return False
        answer = input(
            f"Approve {name} {json.dumps(dict(arguments))}? "
            "It processes measured data. [y/N] "
        )
        return answer.strip().lower() in ("y", "yes")

    return approve


def _workspace(path: Path | None) -> Path:
    if path is not None:
        return path
    from datetime import UTC, datetime

    return (
        Path("experiments/orchestrator") / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    )


def call_tool(
    name: str | None,
    arguments: str,
    workspace: Path,
    registry: Path,
    workers: int,
    approve_all: bool,
) -> bool:
    """Runs one orchestrator tool without an LLM, or lists the tools.

    Returns:
        Whether the call succeeded (no error, status ok if any).
    """
    from photonic_engineering.orchestrator.tools import Toolbox

    toolbox = Toolbox(workspace, registry, workers)
    if name is None:
        for schema in toolbox.schemas():
            function = schema["function"]
            print(f"{function['name']}: {function['description']}")
            properties = function["parameters"].get("properties", {})
            for key, spec in properties.items():
                print(
                    f"    {key}: {spec.get('description', spec.get('type', ''))}"
                )
        return True
    result = toolbox.call(name, arguments, _approver(approve_all))
    print(json.dumps(result, indent=2, default=str))
    return "error" not in result and result.get("status", "ok") == "ok"


def orchestrate(
    goal: str,
    workspace: Path,
    registry: Path,
    workers: int,
    max_steps: int,
    approve_all: bool,
) -> None:
    """Lets an LLM (``PHOTONIC_LLM_*``) plan and call tools for ``goal``.

    Writes ``transcript.json`` and ``summary.md`` to ``workspace`` and
    prints the summary.
    """
    from photonic_engineering.orchestrator.agent import run_agent
    from photonic_engineering.orchestrator.llm import OpenAICompatibleClient
    from photonic_engineering.orchestrator.tools import Toolbox

    client = OpenAICompatibleClient.from_env()
    toolbox = Toolbox(workspace, registry, workers)
    run = run_agent(
        goal,
        client,
        toolbox,
        _approver(approve_all),
        max_steps,
        on_call=lambda c: print(
            f"[{c.step}] {c.tool} {json.dumps(c.arguments, default=str)} -> "
            f"{c.result.get('error') or c.result.get('status', 'ok')} "
            f"({c.seconds:.1f} s)"
        ),
    )
    print(f"\n{run.summary}\n")
    print(f"Transcript and summary in {workspace}/ ({run.stopped}).")


def _print_differences(differences: "list[MetricDifference]") -> None:
    if not differences:
        print("\nReproduced: every metric agrees with the reference run.")
        return
    print(f"\n{len(differences)} metric(s) differ from the reference run:")
    for d in differences:
        print(f"  {d.stage}.{d.metric}: {d.reference!r} -> {d.value!r}")


def _print_medians(summary: pd.DataFrame) -> None:
    columns = [
        "loaded_q",
        "extinction_ratio_db",
        "fsr_nm",
        "n_group",
        "loss_db_per_cm",
        "self_coupling",
        "self_coupling_slope_per_nm",
        "group_index_slope_per_nm",
    ]
    ok = summary[summary["succeeded"]]
    for column in columns:
        low, median, high = ok[column].quantile([0.05, 0.5, 0.95])
        print(
            f"  {column:<24} median {median:<10.4g} [p5 {low:.4g}, p95 {high:.4g}]"
        )


def main(argv: list[str] | None = None) -> None:
    """Parses arguments and dispatches the subcommand."""
    parser = argparse.ArgumentParser(prog="photonic-eng", description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)

    def add_analysis_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--spec", type=Path)
        command.add_argument(
            "--tile-mm",
            type=float,
            help="Group devices into spatial tiles for the held-out split "
            "(for single-die datasets); default groups by die.",
        )
        command.add_argument("--test-fraction", type=float, default=0.3)
        command.add_argument(
            "--dispersion",
            action="store_true",
            help="Fit group-index and coupler dispersion "
            "(recommended for broadband sweeps).",
        )
        command.add_argument("--seed", type=int, default=0)
        command.add_argument(
            "--workers",
            type=int,
            default=1,
            help="Processes for per-device analysis (results are identical).",
        )
        command.add_argument(
            "--usable-band-db",
            type=float,
            help="Analyse only the band where the coupler envelope is within "
            "this many dB of its peak (12 for the UBC sweeps); default: all.",
        )

    demo = commands.add_parser("demo", help="Synthetic multi-die analysis.")
    demo.add_argument("--registry", type=Path, required=True)
    demo.add_argument("--dies", type=int, default=6)
    demo.add_argument("--devices-per-die", type=int, default=8)
    add_analysis_options(demo)

    ingest = commands.add_parser(
        "ingest-ubc", help="Register a UBC SiP-variability chip archive."
    )
    ingest.add_argument("archive", type=Path)
    ingest.add_argument("--registry", type=Path, required=True)
    ingest.add_argument(
        "--second-run",
        action="store_true",
        help="IME_A4_2015_02 only: the re-measurement of dies 2, 3, 5, 6.",
    )

    run = commands.add_parser("analyze", help="Analyse a registered dataset.")
    run.add_argument("--registry", type=Path, required=True)
    run.add_argument("--dataset", required=True)
    add_analysis_options(run)

    ring = commands.add_parser(
        "layout-ring",
        help="Write a CORNERSTONE Si220 ring GDS (needs the layout extra).",
    )
    ring.add_argument("--radius-um", type=float, required=True)
    ring.add_argument("--gap-um", type=float, required=True)
    ring.add_argument("--coupling-length-um", type=float, default=4.0)
    ring.add_argument("--straight-length-um", type=float, default=0.6)
    ring.add_argument("--output", type=Path, required=True)

    optimize = commands.add_parser(
        "design-ring",
        help="Choose ring radius and gap for maximum yield of a spec, then "
        "write its CORNERSTONE layout (needs the layout extra).",
    )
    optimize.add_argument("--spec", type=Path, required=True)
    optimize.add_argument("--output", type=Path, required=True)
    optimize.add_argument("--min-radius-um", type=float, default=5.0)
    optimize.add_argument("--max-radius-um", type=float, default=30.0)
    optimize.add_argument(
        "--gap-sigma-nm",
        type=float,
        help="Assumed fabricated-gap std. dev. (default 10 nm).",
    )
    optimize.add_argument(
        "--loss-db-per-cm",
        type=float,
        help="Mean propagation loss (default: the PDK model's).",
    )
    optimize.add_argument("--samples", type=int, default=200)
    optimize.add_argument("--verification-samples", type=int, default=2000)
    optimize.add_argument("--max-iterations", type=int, default=60)
    optimize.add_argument("--seed", type=int, default=0)

    variation = commands.add_parser(
        "variability",
        help="Mode assignment, Δw/Δh, variance components, spatial model "
        "and yield check for a UBC racetrack dataset.",
    )
    variation.add_argument("--registry", type=Path, required=True)
    variation.add_argument("--dataset", required=True)
    variation.add_argument("--output", type=Path, required=True)
    variation.add_argument("--tile-mm", type=float, default=2.0)
    variation.add_argument("--test-fraction", type=float, default=0.3)
    variation.add_argument("--seed", type=int, default=0)
    variation.add_argument("--usable-band-db", type=float, default=12.0)
    variation.add_argument("--workers", type=int, default=1)
    variation.add_argument("--spec", type=Path)
    variation.add_argument(
        "--repeat-dataset",
        help="A re-measurement of the same devices, for repeatability.",
    )

    bench = commands.add_parser(
        "benchmark",
        help="Run a benchmark suite (benchmarks/*.toml) into a run "
        "directory with provenance, metrics and an HTML report.",
    )
    bench.add_argument("config", type=Path)
    bench.add_argument(
        "--runs-dir", type=Path, default=Path("experiments/benchmarks")
    )
    bench.add_argument("--reports-dir", type=Path, default=Path("reports"))
    bench.add_argument(
        "--reference",
        type=Path,
        help="An earlier run directory of the same suite to compare with.",
    )

    compare = commands.add_parser(
        "compare-runs",
        help="Check that a run reproduces a reference run's metrics.",
    )
    compare.add_argument("reference", type=Path)
    compare.add_argument("run", type=Path)
    compare.add_argument(
        "--rtol", type=float, help="Default: the run's suite tolerance."
    )
    compare.add_argument("--atol", type=float)

    def add_tool_options(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--workspace",
            type=Path,
            help="Output directory (default experiments/orchestrator/<time>).",
        )
        command.add_argument(
            "--registry", type=Path, default=Path("experiments/ubc_registry")
        )
        command.add_argument("--workers", type=int, default=8)
        command.add_argument(
            "--approve-all",
            action="store_true",
            help="Approve every call that processes measured data "
            "(otherwise asked interactively, or denied).",
        )

    tool = commands.add_parser(
        "tool", help="Run one orchestrator tool without an LLM, or list them."
    )
    tool.add_argument("name", nargs="?", help="Omit to list the tools.")
    tool.add_argument(
        "--args", default="{}", help="Tool arguments as a JSON object."
    )
    add_tool_options(tool)

    agent = commands.add_parser(
        "orchestrate",
        help="Let an LLM plan and call the tools for a goal "
        "(PHOTONIC_LLM_BASE_URL, PHOTONIC_LLM_MODEL).",
    )
    agent.add_argument("goal")
    agent.add_argument("--max-steps", type=int, default=12)
    add_tool_options(agent)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.command == "layout-ring":
        try:
            layout = layout_ring(
                args.radius_um,
                args.gap_um,
                args.coupling_length_um,
                args.straight_length_um,
                args.output,
            )
        except ValueError as error:  # design outside PDK or model limits
            parser.error(str(error))
        if layout.violations:
            raise SystemExit(1)
        return
    if args.command == "design-ring":
        gap_sigma_nm = args.gap_sigma_nm
        try:
            violations = design_ring(
                args.spec,
                args.output,
                None if gap_sigma_nm is None else gap_sigma_nm * 1e-3,
                args.loss_db_per_cm,
                (args.min_radius_um, args.max_radius_um),
                args.seed,
                args.samples,
                args.verification_samples,
                args.max_iterations,
            )
        except ValueError as error:  # spec or bounds the model cannot serve
            parser.error(str(error))
        if violations:
            raise SystemExit(1)
        return
    if args.command == "benchmark":
        try:
            failures = benchmark(
                args.config, args.runs_dir, args.reports_dir, args.reference
            )
        except (OSError, ValueError) as error:  # unreadable or invalid suite
            parser.error(str(error))
        if failures:
            raise SystemExit(1)
        return
    if args.command == "tool":
        if not call_tool(
            args.name,
            args.args,
            _workspace(args.workspace),
            args.registry,
            args.workers,
            args.approve_all,
        ):
            raise SystemExit(1)
        return
    if args.command == "orchestrate":
        from photonic_engineering.orchestrator.llm import LLMError

        try:
            orchestrate(
                args.goal,
                _workspace(args.workspace),
                args.registry,
                args.workers,
                args.max_steps,
                args.approve_all,
            )
        except LLMError as error:
            print(f"photonic-eng orchestrate: {error}")
            raise SystemExit(1) from None
        return
    if args.command == "compare-runs":
        try:
            differences = compare_runs(
                args.reference, args.run, args.rtol, args.atol
            )
        except (OSError, ValueError, KeyError) as error:  # not a run directory
            parser.error(str(error))
        if differences:
            raise SystemExit(1)
        return
    registry = MeasurementRegistry(args.registry)
    if args.command == "variability":
        try:
            variability(
                registry,
                args.dataset,
                args.output,
                args.tile_mm,
                args.test_fraction,
                args.seed,
                args.usable_band_db,
                args.workers,
                args.spec,
                args.repeat_dataset,
            )
        except ValueError as error:  # unknown design or unsplittable data
            parser.error(str(error))
        return
    if args.command == "ingest-ubc":
        ingest_ubc(registry, args.archive, args.second_run)
        return
    if args.command == "demo":
        dataset = register_demo_dataset(
            registry, args.dies, args.devices_per_die, args.seed
        )
    else:
        dataset = args.dataset
    analyze(
        registry,
        dataset,
        args.output,
        args.spec,
        args.tile_mm,
        args.test_fraction,
        args.seed,
        args.dispersion,
        args.workers,
        args.usable_band_db,
    )


if __name__ == "__main__":
    main()
