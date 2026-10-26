import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pytest
from src.supports import build_quantile_support
from src.constraints import initialize_feasible_point, check_feasibility
from src.outer_solver import step_size_schedule, solve_outer_optimization

@pytest.fixture
def small_instance():
    sigma0 = 0.3
    times = np.array([0.0, 0.5, 1.0])
    m = 5  # small m for fast tests
    X_hat = build_quantile_support(3, m, sigma0, times)
    return sigma0, times, m, X_hat

def test_step_size_harmonic():
    tau = step_size_schedule(0, 'harmonic', 1.0)
    assert abs(tau - 1.0) < 1e-10
    tau1 = step_size_schedule(1, 'harmonic', 1.0)
    assert abs(tau1 - 0.5) < 1e-10

def test_step_size_sqrt():
    tau = step_size_schedule(0, 'sqrt', 1.0)
    assert abs(tau - 1.0) < 1e-10
    tau1 = step_size_schedule(9, 'sqrt', 1.0)
    assert abs(tau1 - 1/np.sqrt(10)) < 1e-10

def test_step_size_summability():
    # Sum tau_k^2 should be finite (converges) for harmonic and sqrt schedules
    # Test that sum diverges for tau_k (sum = inf) and converges for tau_k^2
    K = 1000
    taus_harmonic = np.array([step_size_schedule(k, 'harmonic', 1.0) for k in range(K)])
    taus_sqrt = np.array([step_size_schedule(k, 'sqrt', 1.0) for k in range(K)])
    # sum tau_k should grow (not converge): sum = sum 1/(k+1) ~ log(K)
    assert np.sum(taus_harmonic) > 5.0  # diverges
    # sum tau_k^2 should be bounded: sum 1/(k+1)^2 converges
    assert np.sum(taus_harmonic**2) < 5.0  # pi^2/6 ≈ 1.645

def test_initialize_feasible(small_instance):
    sigma0, times, m, X_hat = small_instance
    P = initialize_feasible_point(X_hat, epsilon=1e-5, seed=0)
    assert P.shape == (3, m)
    assert np.all(P >= -1e-8)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-5)

def test_solve_outer_small(small_instance):
    sigma0, times, m, X_hat = small_instance
    P_init = initialize_feasible_point(X_hat, epsilon=1e-5, seed=0)
    result = solve_outer_optimization(
        X_hat, sigma0, times, P_init,
        epsilon=1e-5, max_iter=3, tau0=0.2, verbose=False, n_quad=8
    )
    assert 'P_optimal' in result
    assert 'F_history' in result
    assert len(result['F_history']) > 0
    assert np.all(np.isfinite(result['F_history']))
    P_opt = result['P_optimal']
    assert P_opt.shape == (3, m)

def test_feasibility_of_result(small_instance):
    sigma0, times, m, X_hat = small_instance
    P_init = initialize_feasible_point(X_hat, epsilon=1e-5, seed=0)
    result = solve_outer_optimization(
        X_hat, sigma0, times, P_init,
        epsilon=1e-5, max_iter=3, tau0=0.2, verbose=False, n_quad=8
    )
    P_opt = result['P_optimal']
    feas = check_feasibility(P_opt, X_hat, epsilon=1e-5)
    assert feas['nonneg']
    assert feas['row_sums']
