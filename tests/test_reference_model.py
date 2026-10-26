import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pytest
from src.reference_model import (
    gaussian_kernel_params, kernel_variance, kernel_second_moment,
    simulate_kernel_samples, simulate_reference_path, kernel_expect_fn, verify_martingale_property
)

def test_kernel_params_basic():
    mean, var = gaussian_kernel_params(1.0, 0.0, 0.5, 0.3)
    assert abs(mean - 1.0) < 1e-10
    assert abs(var - 0.3**2 * 0.5) < 1e-10

def test_kernel_variance():
    var = kernel_variance(0.0, 1.0, 0.3)
    assert abs(var - 0.09) < 1e-10

def test_kernel_second_moment():
    sm = kernel_second_moment(0.0, 1.0, 0.3)
    assert abs(sm - 0.09) < 1e-10

def test_kernel_second_moment_zero_interval():
    sm = kernel_second_moment(0.5, 0.5, 0.3)
    assert abs(sm) < 1e-10

def test_simulate_kernel_samples_shape():
    rng = np.random.default_rng(42)
    samples = simulate_kernel_samples(0.0, 0.0, 1.0, 0.3, 100, rng)
    assert samples.shape == (100,)

def test_simulate_kernel_samples_mean():
    rng = np.random.default_rng(42)
    samples = simulate_kernel_samples(1.0, 0.0, 1.0, 0.3, 10000, rng)
    assert abs(np.mean(samples) - 1.0) < 0.05

def test_simulate_reference_path_shape():
    rng = np.random.default_rng(42)
    times = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    path = simulate_reference_path(0.0, times, 0.3, rng)
    assert path.shape == (5,)
    assert abs(path[0] - 0.0) < 1e-10

def test_kernel_expect_fn_mean():
    # E[z] where z ~ N(x, var) should be x
    result = kernel_expect_fn(lambda z: z, 1.5, 0.0, 1.0, 0.3)
    assert abs(result - 1.5) < 1e-6

def test_kernel_expect_fn_variance():
    # E[z^2] where z ~ N(x, var) should be x^2 + var
    x, sigma0, h = 1.0, 0.3, 0.5
    var = sigma0**2 * h
    result = kernel_expect_fn(lambda z: z**2, x, 0.0, h, sigma0)
    assert abs(result - (x**2 + var)) < 1e-5

def test_martingale_property():
    err = verify_martingale_property(1.0, 0.0, 1.0, 0.3, n_samples=50000)
    assert err < 0.05
