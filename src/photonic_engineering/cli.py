"""Command-line entry point: ``photonic-eng``."""

import argparse
import dataclasses
import json
import logging
from dataclasses import replace
from pathlib import Path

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
)
from photonic_engineering.simulation.synthetic_measurement import (
    sample_fabricated_ring,
    synthetic_spectrum_db,
)
from photonic_engineering.verification.specification import (
    DeviceSpec,
    compliance_frame,
)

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


def ingest_ubc(registry: MeasurementRegistry, archive: Path) -> str:
    """Registers every spectrum of one UBC chip archive; returns the dataset."""
    dataset = ""
    count = 0
    for spectrum, metadata in ubc_sip_variability.read_chip_archive(archive):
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
) -> None:
    """Characterises a dataset, evaluates held-out groups, checks a spec.

    Writes ``devices.parquet``, ``holdout.json`` and, with a spec,
    ``compliance.parquet`` to ``output``, and prints a summary.
    """
    output.mkdir(parents=True, exist_ok=True)
    analyses = pipeline.analyze_dataset(registry, dataset, fit_dispersion)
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

    run = commands.add_parser("analyze", help="Analyse a registered dataset.")
    run.add_argument("--registry", type=Path, required=True)
    run.add_argument("--dataset", required=True)
    add_analysis_options(run)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    registry = MeasurementRegistry(args.registry)
    if args.command == "ingest-ubc":
        ingest_ubc(registry, args.archive)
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
    )


if __name__ == "__main__":
    main()
