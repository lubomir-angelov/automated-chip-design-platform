"""Command-line entry point: ``photonic-eng``."""

import argparse
import dataclasses
import json
import logging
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
    from photonic_engineering.design.planar_pic.ring import RingLayout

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
