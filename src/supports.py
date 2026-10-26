"""
supports.py
===========
Finite support grid generation for multimarginal optimal transport.

For n_times time points and m support points per time, builds X_hat of shape
(n_times, m) satisfying the nesting/interiority condition:

    x_hat_{i,j} ∈ int(co({x_hat_{i+1,k}}_k))  for all i < n_times-1, all j.

In 1D, co({x_hat_{i+1,k}}_k) is simply the interval
[min_k x_hat_{i+1,k}, max_k x_hat_{i+1,k}].
"""

import numpy as np
import scipy.stats as st


def build_quantile_support(
    n_times: int,
    m: int,
    sigma0: float,
    times: np.ndarray,
    x0: float = 0.0,
    n_std: float = 3.5,
) -> np.ndarray:
    """Build a support grid of shape (n_times, m) using quantile points.

    At time t the reference marginal is N(x0, sigma0^2 * t).  For t=0 a
    narrow Gaussian spread is used instead.  The m support points are the
    quantiles of the marginal at evenly-spaced probability levels inside
    (eps, 1-eps) with eps = 1/(2*m+2).

    Nesting is enforced by expanding later time supports by a small margin
    factor (1 + 0.1) so that each point at time i is strictly interior to
    the support range at time i+1.

    Parameters
    ----------
    n_times:
        Number of time points.
    m:
        Number of support atoms per time step.
    sigma0:
        Constant volatility of the reference diffusion.
    times:
        Monotone increasing time grid of shape (n_times,).
    x0:
        Starting point of the process (default 0.0).
    n_std:
        Number of standard deviations used for the fallback range (unused
        directly here but kept for API consistency).

    Returns
    -------
    np.ndarray
        Shape (n_times, m).
    """
    eps = 1.0 / (2 * m + 2)
    prob_levels = np.linspace(eps, 1.0 - eps, m)
    margin = 0.1

    X_hat = np.zeros((n_times, m))
    for i in range(n_times):
        t = times[i]
        if t <= 0.0:
            # t = 0: narrow spread around x0
            std = sigma0 * 1e-3 if sigma0 > 0 else 1e-3
        else:
            std = sigma0 * np.sqrt(t)
        # Quantile points from N(x0, std^2)
        X_hat[i] = st.norm.ppf(prob_levels, loc=x0, scale=std)

    # Enforce nesting: X_hat[i] must lie strictly inside range of X_hat[i+1].
    # Expand later-time supports by (1+margin) relative to the earlier support
    # range, iterating from the last interval backwards.
    for i in range(n_times - 2, -1, -1):
        lo_next = X_hat[i + 1].min()
        hi_next = X_hat[i + 1].max()
        lo_curr = X_hat[i].min()
        hi_curr = X_hat[i].max()
        # If current support is not strictly inside next, expand next.
        if lo_curr <= lo_next or hi_curr >= hi_next:
            center = 0.5 * (lo_next + hi_next)
            half_range = max(hi_curr - lo_curr, hi_next - lo_next) * (1.0 + margin)
            X_hat[i + 1] = np.linspace(
                center - half_range, center + half_range, m
            )

    return X_hat


def check_nesting_condition(X_hat: np.ndarray) -> bool:
    """Check the 1D nesting condition for all consecutive time pairs.

    For all i and j: X_hat[i, j] is strictly between
    min(X_hat[i+1, :]) and max(X_hat[i+1, :]).

    Parameters
    ----------
    X_hat:
        Support grid of shape (n_times, m).

    Returns
    -------
    bool
        True if all nesting conditions hold.
    """
    n_times = X_hat.shape[0]
    for i in range(n_times - 1):
        lo = X_hat[i + 1].min()
        hi = X_hat[i + 1].max()
        if not np.all((X_hat[i] > lo) & (X_hat[i] < hi)):
            return False
    return True


def build_uniform_support(
    n_times: int,
    m: int,
    sigma0: float,
    times: np.ndarray,
    x0: float = 0.0,
    n_std: float = 3.5,
) -> np.ndarray:
    """Build uniformly-spaced support grids satisfying the nesting condition.

    At each time t the grid spans n_std standard deviations of N(x0, sigma0^2*t)
    on either side of x0.  Later-time grids are expanded by a small margin so
    that the strict interiority condition holds for all earlier times.

    Parameters
    ----------
    n_times:
        Number of time points.
    m:
        Number of support atoms per time step.
    sigma0:
        Constant volatility.
    times:
        Monotone increasing time grid of shape (n_times,).
    x0:
        Starting point.
    n_std:
        Number of standard deviations for the grid half-width.

    Returns
    -------
    np.ndarray
        Shape (n_times, m).
    """
    margin = 0.1
    X_hat = np.zeros((n_times, m))

    for i in range(n_times):
        t = times[i]
        std = sigma0 * np.sqrt(t) if t > 0 else sigma0 * 1e-3
        half = max(n_std * std, 1e-4)
        X_hat[i] = np.linspace(x0 - half, x0 + half, m)

    # Expand later supports to enforce strict nesting.
    for i in range(n_times - 2, -1, -1):
        lo_curr = X_hat[i].min()
        hi_curr = X_hat[i].max()
        lo_next = X_hat[i + 1].min()
        hi_next = X_hat[i + 1].max()
        if lo_curr <= lo_next or hi_curr >= hi_next:
            center = x0
            half_range = max(hi_curr - lo_curr, hi_next - lo_next) * (1.0 + margin) / 2.0
            X_hat[i + 1] = np.linspace(center - half_range, center + half_range, m)

    return X_hat


def compute_nesting_margin(X_hat: np.ndarray) -> float:
    """Return the minimum nesting margin over all time pairs and atoms.

    The margin for atom j at time i is defined as the minimum of:
        X_hat[i, j] - min(X_hat[i+1, :])
        max(X_hat[i+1, :]) - X_hat[i, j]

    A positive value means strict nesting holds.

    Parameters
    ----------
    X_hat:
        Support grid of shape (n_times, m).

    Returns
    -------
    float
        Minimum margin across all (i, j) pairs.
    """
    n_times = X_hat.shape[0]
    min_margin = np.inf
    for i in range(n_times - 1):
        lo_next = X_hat[i + 1].min()
        hi_next = X_hat[i + 1].max()
        for j in range(X_hat.shape[1]):
            margin_lo = X_hat[i, j] - lo_next
            margin_hi = hi_next - X_hat[i, j]
            min_margin = min(min_margin, margin_lo, margin_hi)
    return float(min_margin)
