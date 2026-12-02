"""Command-line entry point: ``photonic-eng``."""

import argparse
import logging
from pathlib import Path

import numpy as np

from photonic_engineering.characterization.parameter_extraction import (
    ExtractionError,
    extract_resonances,
)
from photonic_engineering.characterization.preprocessing import (
    normalize_envelope,
)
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
from photonic_engineering.optimization.calibration import (
    CalibrationError,
    calibrate_ring,
)
from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
)
from photonic_engineering.simulation.synthetic_measurement import (
    sample_fabricated_ring,
    synthetic_spectrum_db,
)

logger = logging.getLogger(__name__)

_DEMO_NOMINAL = RingParameters(
    length_um=2 * np.pi * 10,
    n_eff=2.44,
    n_group=4.2,
    loss_db_per_cm=3.0,
    self_coupling=0.995,
)
_DEMO_PROCESS = ProcessProvenance(
    foundry="synthetic", platform="SOI 220 nm", synthetic=True
)


def run_demo(registry_root: Path, n_devices: int, seed: int) -> None:
    """Registers a synthetic die, then characterises and calibrates it.

    Prints one row per device. All data is synthetic and labelled as such.
    """
    registry = MeasurementRegistry(registry_root)
    dataset = f"synthetic-demo-seed{seed}"
    rng = np.random.default_rng(seed)
    wavelength_nm = np.arange(1530.0, 1570.0, 0.002)
    for index in range(n_devices):
        truth = sample_fabricated_ring(_DEMO_NOMINAL, rng)
        spectrum = Spectrum(
            wavelength_nm,
            synthetic_spectrum_db(wavelength_nm, truth, rng),
            PowerUnit.DB,
        )
        registry.register(
            spectrum,
            MeasurementMetadata(
                dataset=dataset,
                process=_DEMO_PROCESS,
                device=DeviceIdentity(
                    wafer="W0", die="D0", device=f"ring_{index:02d}"
                ),
                polarization="TE",
                nominal_design={"radius_um": 10.0},
            ),
        )

    print(
        f"{'device':<9}{'λ_res nm':>10}{'Q':>9}{'ER dB':>7}"
        f"{'n_eff ±95%':>20}{'loss dB/cm':>12}{'t':>8}"
        f"{'RMS nom→cal':>17}"
    )
    records = [r for r in registry.records() if r.dataset == dataset]
    for record in sorted(records, key=lambda r: r.device.device):
        normalized = normalize_envelope(
            registry.load_spectrum(record.measurement_id)
        )
        try:
            resonances = extract_resonances(normalized)
            result = calibrate_ring(normalized, resonances, _DEMO_NOMINAL)
        except (ExtractionError, CalibrationError) as error:
            logger.warning("%s: %s", record.device.device, error)
            continue
        center = min(resonances, key=lambda r: abs(r.wavelength_nm - 1550))
        fit = result.parameters
        low, high = result.confidence_95["n_eff"]
        print(
            f"{record.device.device:<9}{center.wavelength_nm:>10.3f}"
            f"{center.loaded_q:>9.0f}{center.extinction_ratio_db:>7.1f}"
            f"{fit.n_eff:>11.5f} ±{(high - low) / 2:.0e}"
            f"{fit.loss_db_per_cm:>12.2f}{fit.self_coupling:>8.4f}"
            f"{result.nominal_rms_residual:>9.4f}→{result.rms_residual:.4f}"
        )


def main(argv: list[str] | None = None) -> None:
    """Parses arguments and dispatches the subcommand."""
    parser = argparse.ArgumentParser(prog="photonic-eng", description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser(
        "demo", help="Synthetic register → extract → calibrate loop."
    )
    demo.add_argument("--registry", type=Path, required=True)
    demo.add_argument("--devices", type=int, default=8)
    demo.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.command == "demo":
        run_demo(args.registry, args.devices, args.seed)


if __name__ == "__main__":
    main()
