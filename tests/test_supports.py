import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pytest
from src.supports import build_quantile_support, check_nesting_condition, build_uniform_support, compute_nesting_margin

def test_build_quantile_support_shape():
    times = np.linspace(0, 1, 4)
    X_hat = build_quantile_support(4, 10, 0.3, times)
    assert X_hat.shape == (4, 10)

def test_nesting_condition_quantile():
    times = np.linspace(0, 1, 4)
    X_hat = build_quantile_support(4, 10, 0.3, times)
    assert check_nesting_condition(X_hat)

def test_nesting_condition_uniform():
    times = np.linspace(0, 1, 4)
    X_hat = build_uniform_support(4, 10, 0.3, times)
    assert check_nesting_condition(X_hat)

def test_nesting_margin_positive():
    times = np.linspace(0, 1, 4)
    X_hat = build_quantile_support(4, 10, 0.3, times)
    margin = compute_nesting_margin(X_hat)
    assert margin > 0

def test_support_sorted():
    times = np.linspace(0, 1, 3)
    X_hat = build_quantile_support(3, 8, 0.3, times)
    for i in range(X_hat.shape[0]):
        assert np.all(np.diff(X_hat[i]) > 0), f'Support at time {i} not sorted'

def test_support_single_time():
    times = np.array([0.0, 1.0])
    X_hat = build_quantile_support(2, 5, 0.3, times)
    assert X_hat.shape == (2, 5)
    assert check_nesting_condition(X_hat)

def test_nesting_condition_failing():
    # Manually create a grid that violates nesting
    X_hat = np.array([[0.0, 1.0], [0.1, 0.9]])  # time 0 support outside time 1
    assert not check_nesting_condition(X_hat)
