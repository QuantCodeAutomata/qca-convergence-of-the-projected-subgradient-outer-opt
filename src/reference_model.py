"""
reference_model.py
==================
1D additive Brownian reference martingale model.

The reference diffusion is  dM_hat_t = sigma0 * dB_t  (constant volatility).
The transition kernel is:

    q_x^{s,t} = Law(M_hat_t | M_hat_s = x) = N(x, sigma0^2 * (t - s)).
"""

from typing import Optional

import numpy as np
import scipy.stats as st


def gaussian_kernel_params(
    x: float, s: float, t: float, sigma0: float
) -> tuple[float, float]:
    """Return (mean, variance) of the Gaussian kernel q_x^{s,t}.

    Parameters
    ----------
    x:
        Conditioning point M_hat_s = x.
    s:
        Start time.
    t:
        End time (t > s).
    sigma0:
        Constant volatility of the reference diffusion.

    Returns
    -------
    (mean, variance) : tuple[float, float]
        mean  = x
        variance = sigma0^2 * (t - s)
    """
    return x, sigma0 ** 2 * (t - s)


def kernel_variance(s: float, t: float, sigma0: float) -> float:
    """Return the variance sigma0^2 * (t - s) of the transition kernel.

    Parameters
    ----------
    s:
        Start time.
    t:
        End time (t > s).
    sigma0:
        Constant volatility.

    Returns
    -------
    float
        sigma0^2 * (t - s).
    """
    return sigma0 ** 2 * (t - s)


def kernel_second_moment(s: float, t: float, sigma0: float) -> float:
    """Return E[z^2] for z ~ q_0^{s,t} (centered kernel).

    For z ~ N(0, sigma0^2 * (t-s)), E[z^2] = sigma0^2 * (t-s).

    Parameters
    ----------
    s:
        Start time.
    t:
        End time (t > s).
    sigma0:
        Constant volatility.

    Returns
    -------
    float
    """
    return sigma0 ** 2 * (t - s)


def simulate_kernel_samples(
    x: float,
    s: float,
    t: float,
    sigma0: float,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n_samples from N(x, sigma0^2*(t-s)).

    Parameters
    ----------
    x:
        Conditioning point.
    s:
        Start time.
    t:
        End time (t > s).
    sigma0:
        Constant volatility.
    n_samples:
        Number of samples to draw.
    rng:
        NumPy random Generator.

    Returns
    -------
    np.ndarray
        Shape (n_samples,).
    """
    mean, var = gaussian_kernel_params(x, s, t, sigma0)
    return rng.normal(loc=mean, scale=np.sqrt(var), size=n_samples)


def simulate_reference_path(
    x0: float,
    times: np.ndarray,
    sigma0: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate a single path of dM_hat_t = sigma0 dB_t starting at x0.

    Parameters
    ----------
    x0:
        Initial value at times[0].
    times:
        Monotone increasing time grid of shape (n_times,).
    sigma0:
        Constant volatility.
    rng:
        NumPy random Generator.

    Returns
    -------
    np.ndarray
        Shape (len(times),) with M_hat_{times[i]}.
    """
    path = np.empty(len(times))
    path[0] = x0
    for i in range(1, len(times)):
        dt = times[i] - times[i - 1]
        path[i] = path[i - 1] + sigma0 * np.sqrt(dt) * rng.standard_normal()
    return path


def kernel_expect_fn(
    fn: callable,
    x: float,
    s: float,
    t: float,
    sigma0: float,
    n_quad: int = 20,
) -> float:
    """Compute E_{z ~ N(x, sigma0^2*(t-s))}[fn(z)] via Gauss-Hermite quadrature.

    Parameters
    ----------
    fn:
        Scalar function to integrate.
    x:
        Conditioning point.
    s:
        Start time.
    t:
        End time (t > s).
    sigma0:
        Constant volatility.
    n_quad:
        Number of quadrature nodes.

    Returns
    -------
    float
        Approximate expectation.
    """
    var = kernel_variance(s, t, sigma0)
    nodes, weights = np.polynomial.hermite.hermgauss(n_quad)
    # Transform: z = x + sqrt(2 * var) * node
    z_pts = x + np.sqrt(2.0 * var) * nodes
    fn_vals = np.array([fn(z) for z in z_pts])
    # Gauss-Hermite: integral exp(-t^2) f(t) dt ≈ sum w_i f(t_i)
    # E[f(Z)] = (1/sqrt(pi)) * sum w_i * f(x + sqrt(2*var)*t_i)
    return np.dot(weights, fn_vals) / np.sqrt(np.pi)


def verify_martingale_property(
    x: float,
    s: float,
    t: float,
    sigma0: float,
    n_samples: int = 10000,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Verify E[M_hat_t | M_hat_s = x] ≈ x by Monte Carlo.

    Parameters
    ----------
    x:
        Conditioning point.
    s:
        Start time.
    t:
        End time (t > s).
    sigma0:
        Constant volatility.
    n_samples:
        Number of Monte Carlo samples.
    rng:
        NumPy random Generator; created with default seed if None.

    Returns
    -------
    float
        Absolute error |E_MC[M_hat_t] - x|.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    samples = simulate_kernel_samples(x, s, t, sigma0, n_samples, rng)
    return float(np.abs(samples.mean() - x))
