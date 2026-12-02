from types import SimpleNamespace
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult

from photonic_engineering.fitting import parameter_covariance


def _result(jacobian: NDArray[np.float64], cost: float) -> OptimizeResult:
    """The two fields ``parameter_covariance`` reads."""
    return cast(OptimizeResult, SimpleNamespace(jac=jacobian, cost=cost))


def test_non_finite_jacobian_gives_nan_covariance_not_an_error() -> None:
    # A resonance fit pinned at a·t → 1 on a noise dip (IME wafer, die 6)
    # had one infinite Jacobian entry, which made the SVD in pinv fail.
    jacobian = np.ones((10, 4))
    jacobian[3, 1] = np.inf
    result = _result(jacobian, 0.5)
    covariance = parameter_covariance(result)
    assert covariance.shape == (4, 4) and np.isnan(covariance).all()


def test_finite_jacobian_covariance_is_unchanged() -> None:
    jacobian = np.column_stack([np.ones(10), np.arange(10.0)])
    result = _result(jacobian, 0.5 * 8)  # s² = 1
    np.testing.assert_allclose(
        parameter_covariance(result), np.linalg.inv(jacobian.T @ jacobian)
    )
