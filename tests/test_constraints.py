import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pytest
from src.supports import build_quantile_support
from src.constraints import (
    build_feasible_p_cvxpy, check_feasibility, project_onto_feasible,
    initialize_feasible_point, compute_payoff_residuals
)

@pytest.fixture
def tiny_instance():
    times = np.array([0.0, 0.5, 1.0])
    X_hat = build_quantile_support(3, 6, 0.3, times)
    return X_hat, times

def test_check_feasibility_uniform(tiny_instance):
    X_hat, times = tiny_instance
    m = X_hat.shape[1]
    P = np.ones((3, m)) / m  # uniform weights
    feas = check_feasibility(P, X_hat, epsilon=0.0)
    assert feas['nonneg']
    assert feas['row_sums']

def test_project_onto_feasible(tiny_instance):
    X_hat, times = tiny_instance
    m = X_hat.shape[1]
    P_hat = np.random.default_rng(0).random((3, m))
    P_proj = project_onto_feasible(P_hat, X_hat, epsilon=1e-6)
    assert P_proj.shape == (3, m)
    # Check row sums
    assert np.allclose(P_proj.sum(axis=1), 1.0, atol=1e-4)
    # Check nonnegativity
    assert np.all(P_proj >= -1e-5)

def test_initialize_feasible_basic(tiny_instance):
    X_hat, times = tiny_instance
    P = initialize_feasible_point(X_hat, epsilon=1e-5, seed=42)
    assert P.shape == X_hat.shape
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-4)
    assert np.all(P >= -1e-5)

def test_payoff_residuals_zero(tiny_instance):
    X_hat, times = tiny_instance
    m = X_hat.shape[1]
    P = np.ones((3, m)) / m  # uniform
    # Compute expected value of x at time 2 (should be mean of X_hat[2, :])
    phi = X_hat[2, :]  # identity payoff
    c = np.dot(P[2, :], phi)
    payoff_constraints = [(2, phi, c)]
    residuals = compute_payoff_residuals(P, X_hat, payoff_constraints)
    assert abs(residuals[0]) < 1e-10

def test_payoff_constraint_feasible(tiny_instance):
    X_hat, times = tiny_instance
    m = X_hat.shape[1]
    P_uniform = np.ones((3, m)) / m
    phi = np.maximum(X_hat[2, :] - 0.0, 0)  # call payoff at strike 0
    c = np.dot(P_uniform[2, :], phi)
    payoff_constraints = [(2, phi, c)]
    P_hat = np.ones((3, m)) / m
    P_proj, Gamma_list, status = build_feasible_p_cvxpy(P_hat, X_hat, epsilon=1e-6, payoff_constraints=payoff_constraints)
    assert status in ['optimal', 'optimal_inaccurate']
    # Check constraint satisfaction
    achieved = np.dot(P_proj[2, :], phi)
    assert abs(achieved - c) < 1e-3
