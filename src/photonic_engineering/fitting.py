"""Shared statistics for nonlinear least-squares fits."""

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult


def parameter_covariance(result: OptimizeResult) -> NDArray[np.float64]:
    """Asymptotic covariance ``s² (JᵀJ)⁺`` of a ``least_squares`` result.

    ``s²`` is the residual variance, so the estimate assumes independent,
    homoscedastic residuals and a locally linear model. Parameters the data
    cannot constrain get large variances instead of an error. A non-finite
    Jacobian (a fit driven to a singular edge of its model, e.g. a·t → 1 on
    a noise feature) gives an all-NaN covariance: "not estimable".

    Raises:
        ValueError: There are no residual degrees of freedom.
    """
    jacobian = np.asarray(result.jac, dtype=np.float64)
    n_samples, n_params = jacobian.shape
    dof = n_samples - n_params
    if dof <= 0:
        raise ValueError(
            f"{n_samples} samples cannot constrain {n_params} parameters."
        )
    if not np.isfinite(jacobian).all():
        return np.full((n_params, n_params), np.nan)
    residual_variance = 2 * float(result.cost) / dof
    covariance: NDArray[np.float64] = (
        np.linalg.pinv(jacobian.T @ jacobian) * residual_variance
    )
    return covariance


def hit_bound(result: OptimizeResult) -> bool:
    """Whether any parameter finished on an active bound."""
    return bool(np.any(result.active_mask != 0))
