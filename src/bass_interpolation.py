"""
bass_interpolation.py
=====================
Continuous-time interpolation for the Bass extension (Experiment 3).

For the additive 1D q_x-Bass setting, the interval cost on [s, t] equals the
weak transport cost WT_I^q(eta_s, eta_t), which is recovered from the dual
solution.  These functions aggregate interval costs into a total continuous-time
calibration cost and provide a path simulator for the Bass extension.
"""

from typing import Optional

import numpy as np
import scipy.stats as st


def interpolate_interval_cost(
    x_support: np.ndarray,
    mu_weights: np.ndarray,
    y_support: np.ndarray,
    nu_weights: np.ndarray,
    s: float,
    t: float,
    sigma0: float,
    dual_solution: dict,
    n_mc: int = 5000,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Return the continuous-time interval cost for one interval [s, t].

    For the additive 1D Bass extension the interval cost equals the weak
    transport cost, already computed in ``dual_solution['wt_value']``.

    Parameters
    ----------
    x_support:
        Source support atoms, shape (m_mu,).
    mu_weights:
        Source probability weights.
    y_support:
        Target support atoms, shape (m_nu,).
    nu_weights:
        Target probability weights.
    s:
        Interval start time.
    t:
        Interval end time.
    sigma0:
        Reference volatility.
    dual_solution:
        Dict returned by ``one_step_dual.optimize_dual_1d``, containing at
        least ``'wt_value'``.
    n_mc:
        Number of Monte Carlo samples (unused; kept for API consistency).
    rng:
        Random Generator (unused; kept for API consistency).

    Returns
    -------
    float
        Weak transport cost WT_I^q(eta_s, eta_t).
    """
    return float(dual_solution["wt_value"])


def estimate_continuous_cost(
    X_hat: np.ndarray,
    P: np.ndarray,
    times: np.ndarray,
    sigma0: float,
    dual_solutions: list,
    n_mc: int = 5000,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Estimate the total continuous-time calibration cost J = sum_i cost_i.

    Parameters
    ----------
    X_hat:
        Support grid of shape (n_times, m).
    P:
        Weight matrix of shape (n_times, m).
    times:
        Monotone increasing time grid of shape (n_times,).
    sigma0:
        Reference volatility.
    dual_solutions:
        List of dual solution dicts, one per interval.
    n_mc:
        Monte Carlo samples per interval.
    rng:
        Random Generator.

    Returns
    -------
    float
        Total cost J.
    """
    n_times = X_hat.shape[0]
    n_intervals = n_times - 1
    total = 0.0
    for i in range(n_intervals):
        cost_i = interpolate_interval_cost(
            x_support=X_hat[i],
            mu_weights=P[i],
            y_support=X_hat[i + 1],
            nu_weights=P[i + 1],
            s=float(times[i]),
            t=float(times[i + 1]),
            sigma0=sigma0,
            dual_solution=dual_solutions[i],
            n_mc=n_mc,
            rng=rng,
        )
        total += cost_i
    return total


def compute_mesh_gap(
    F_discrete: float,
    J_continuous: float,
) -> float:
    """Compute the gap Delta = J_continuous - F_discrete.

    A small positive gap indicates good approximation of the continuous-time
    cost by the discrete mesh objective.

    Parameters
    ----------
    F_discrete:
        Discrete objective value F_tilde(P).
    J_continuous:
        Continuous-time cost estimate J.

    Returns
    -------
    float
    """
    return float(J_continuous - F_discrete)


def simulate_bass_path(
    x0: float,
    times: np.ndarray,
    sigma0: float,
    a_maps: list,
    dual_solutions: list,
    rng: Optional[np.random.Generator] = None,
    n_steps_per_interval: int = 10,
) -> np.ndarray:
    """Simulate one path of the Bass extension.

    For each interval [s_i, s_{i+1}]:
      1. Start at X_{s_i}.
      2. Draw an endpoint via the Bass coupling:
         z ~ N(X_{s_i}, sigma0^2 * h_i)
         u = a_i(X_{s_i}) + z  (shifted evaluation point)
      3. Map u to nu_{i+1} via quantile transport.

    ``a_maps[i]`` should be callable (or None to use the optimal shift from
    ``dual_solutions[i]['a_optimal']`` evaluated by nearest-neighbour look-up
    against a pre-specified grid).  Since a_maps comes from the discrete
    dual optimisation, the nearest source atom is used.

    Parameters
    ----------
    x0:
        Initial value at times[0].
    times:
        Monotone increasing time grid of shape (n_times,).
    sigma0:
        Reference volatility.
    a_maps:
        List of length n_intervals.  Each element is either a callable
        x -> a(x) or None (falls back to nearest-atom look-up using
        ``dual_solutions[i]['a_optimal']``).
    dual_solutions:
        List of dual solution dicts, one per interval.
    rng:
        NumPy random Generator; created with default seed if None.
    n_steps_per_interval:
        Fine-grid steps within each interval (used for internal BM).

    Returns
    -------
    np.ndarray
        Simulated path of shape (len(times),).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    n_times = len(times)
    n_intervals = n_times - 1
    path = np.empty(n_times)
    path[0] = x0

    for i in range(n_intervals):
        x_curr = path[i]
        h = float(times[i + 1] - times[i])
        kvar = sigma0 ** 2 * h

        # Determine shift a(x_curr)
        sol = dual_solutions[i]
        if a_maps[i] is not None:
            a_val = float(a_maps[i](x_curr))
        else:
            # Nearest-atom look-up
            x_support = sol.get("x_support", None)
            a_optimal = sol["a_optimal"]
            if x_support is not None:
                idx = int(np.argmin(np.abs(x_support - x_curr)))
            else:
                idx = int(np.argmin(np.abs(
                    np.linspace(-1, 1, len(a_optimal)) - x_curr
                )))
            a_val = float(a_optimal[idx])

        # Draw z ~ N(x_curr, kvar)  →  evaluation point = a_val + z
        z = rng.normal(loc=x_curr, scale=np.sqrt(kvar))
        u = a_val + z

        # Map u to nu_{i+1} via quantile transport
        # nu_{i+1} is represented as discrete atoms from dual_solutions[i]
        # We treat u as a quantile of the mixture distribution and map to nu.
        # Approximation: clamp u to the range of y_support and do linear interp.
        y_support = sol.get("y_support", np.array([u]))
        nu_weights = sol.get("nu_weights", np.ones(len(y_support)) / len(y_support))

        # Compute CDF of nu at atom locations and do inverse transform
        nu_sorted_idx = np.argsort(y_support)
        y_sorted = y_support[nu_sorted_idx]
        w_sorted = nu_weights[nu_sorted_idx]
        cdf_nu = np.cumsum(w_sorted)
        # CDF of the single draw u: 0 if u < y_sorted[0], 1 if u >= y_sorted[-1]
        u_quantile = st.norm.cdf(u, loc=x_curr + a_val, scale=np.sqrt(kvar))
        # Inverse CDF of nu
        idx_q = np.searchsorted(cdf_nu, u_quantile)
        idx_q = int(np.clip(idx_q, 0, len(y_sorted) - 1))
        path[i + 1] = y_sorted[idx_q]

    return path
