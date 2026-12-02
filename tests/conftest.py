"""Shared synthetic fixtures; no real measurement data is used in tests."""

import numpy as np
import pytest
from numpy.typing import NDArray

from photonic_engineering.simulation.compact_models.ring_resonator import (
    RingParameters,
)


@pytest.fixture
def nominal_ring() -> RingParameters:
    """A 10 µm radius SOI ring, slightly over-coupled (t < a ≈ 0.998)."""
    return RingParameters(
        length_um=2 * np.pi * 10,
        n_eff=2.44,
        n_group=4.2,
        loss_db_per_cm=3.0,
        self_coupling=0.995,
    )


@pytest.fixture
def wavelength_nm() -> NDArray[np.float64]:
    """A 40 nm C-band sweep at 2 pm resolution."""
    return np.arange(1530.0, 1570.0, 0.002)
