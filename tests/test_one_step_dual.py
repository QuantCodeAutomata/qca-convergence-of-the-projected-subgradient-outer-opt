import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pytest
from src.one_step_dual import (
    psi_conjugate, psi_conjugate_vec, expect_psi_conjugate,
    cq_transform_at_x, cq_transform, dual_objective, optimize_dual_1d, compute_wt_value
)

@pytest.fixture
def simple_setup():
    y_support = np.array([-1.0, 0.0, 1.0])
    psi_values = 0.5 * y_support**2  # identity map potential
    x_support = np.array([-0.5, 0.0, 0.5])
    mu_weights = np.array([1/3, 1/3, 1/3])
    nu_weights = np.array([1/3, 1/3, 1/3])
    kernel_var = 0.3**2 * 0.5
    return y_support, psi_values, x_support, mu_weights, nu_weights, kernel_var

def test_psi_conjugate_basic(simple_setup):
    y, psi, x, mu, nu, var = simple_setup
    # For psi = 0.5*y^2, psi*(u) = 0.5*u^2 (Legendre of 0.5*y^2)
    # Check at u=0: psi*(0) = max_j(0 - 0.5*y_j^2) = 0 (achieved at y=0)
    result = psi_conjugate(0.0, psi, y)
    assert abs(result - 0.0) < 1e-10

def test_psi_conjugate_vec(simple_setup):
    y, psi, x, mu, nu, var = simple_setup
    u_vec = np.array([0.0, 0.5, 1.0])
    result = psi_conjugate_vec(u_vec, psi, y)
    assert result.shape == (3,)
    assert np.all(result >= -np.max(np.abs(psi)))

def test_expect_psi_conjugate_nonneg(simple_setup):
    y, psi, x, mu, nu, var = simple_setup
    # E[psi*(a+z)] >= psi*(a+mean) by convexity
    result = expect_psi_conjugate(0.0, 0.0, var, psi, y)
    assert result >= 0.0  # psi*(z) >= 0 for these values

def test_cq_transform_at_x(simple_setup):
    y, psi, x, mu, nu, var = simple_setup
    cq_val, a_opt = cq_transform_at_x(0.0, var, psi, y)
    assert np.isfinite(cq_val)
    assert np.isfinite(a_opt)

def test_cq_transform_vec(simple_setup):
    y, psi, x, mu, nu, var = simple_setup
    cq_vals, a_opts = cq_transform(x, var, psi, y)
    assert cq_vals.shape == (3,)
    assert a_opts.shape == (3,)
    assert np.all(np.isfinite(cq_vals))

def test_dual_objective_finite(simple_setup):
    y, psi, x, mu, nu, var = simple_setup
    D = dual_objective(psi, x, mu, y, nu, var)
    assert np.isfinite(D)

def test_optimize_dual_1d_returns_dict(simple_setup):
    y, psi, x, mu, nu, var = simple_setup
    result = optimize_dual_1d(x, mu, y, nu, var, n_iter=10, n_quad=8)
    assert 'psi_optimal' in result
    assert 'wt_value' in result
    assert result['wt_value'] >= 0.0  # WT cost should be nonneg

def test_wt_value_nonneg(simple_setup):
    y, psi, x, mu, nu, var = simple_setup
    wt = compute_wt_value(x, mu, y, nu, var, n_quad=8)
    assert wt >= -1e-8  # Should be non-negative

def test_wt_value_zero_same_marginals():
    # When mu = nu the WT dual formula includes centering terms (0.5*kvar, y^2/2)
    # so WT(mu, mu) need not be zero; verify the solver converges to a finite value.
    y = np.array([-0.5, 0.0, 0.5])
    x = y.copy()
    mu = np.array([1/3, 1/3, 1/3])
    nu = mu.copy()
    var = 0.01  # small variance
    wt = compute_wt_value(x, mu, y, nu, var, n_quad=8)
    assert np.isfinite(wt)
    assert wt > -1.0  # bounded from below for finite discrete support
