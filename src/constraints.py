"""
constraints.py
==============
Feasible set K_{T,X_hat} for multimarginal weight matrices P.

The feasible set for P (n_times × m weight matrix) consists of:
  1. Nonnegativity: p_{ij} >= 0
  2. Row sums = 1: sum_j p_{ij} = 1 for all i
  3. Convex-order feasibility: for each consecutive pair (eta_i, eta_{i+1})
     there exists a martingale coupling Gamma^{(i)} of shape (m, m) with:
       Gamma^{(i)}_{jk} >= 0
       sum_k Gamma^{(i)}_{jk} = p_{ij}          (source marginal)
       sum_j Gamma^{(i)}_{jk} = p_{(i+1),k}     (target marginal)
       sum_k Gamma^{(i)}_{jk} * X_hat[i+1,k] = p_{ij} * X_hat[i,j]  (martingale)
  4. Optional payoff constraints: sum_j p_{ij} * phi_j = c
  5. Interior buffer: p_{ij} >= epsilon / m
"""

from typing import Optional

import cvxpy as cp
import numpy as np
import scipy.optimize as sco


def build_feasible_p_cvxpy(
    P_hat: np.ndarray,
    X_hat: np.ndarray,
    epsilon: float = 1e-6,
    payoff_constraints: Optional[list] = None,
) -> tuple:
    """Project P_hat onto the feasible set K^epsilon via a cvxpy QP.

    Minimise  ||P - P_hat||_F^2  subject to all feasibility constraints.

    Parameters
    ----------
    P_hat:
        Initial weight matrix of shape (n_times, m).
    X_hat:
        Support grid of shape (n_times, m).
    epsilon:
        Interior buffer; enforces p_{ij} >= epsilon / m.
    payoff_constraints:
        List of (i, phi_values, c) tuples.  For each tuple, adds the
        constraint sum_j P[i,j] * phi_values[j] = c.

    Returns
    -------
    (P_proj, Gamma_list, status) : tuple
        P_proj     – np.ndarray of shape (n_times, m).
        Gamma_list – list of (n_times-1) coupling arrays, each (m, m).
        status     – 'optimal' or 'infeasible'.
    """
    n_times, m = X_hat.shape
    n_intervals = n_times - 1

    P = cp.Variable((n_times, m), nonneg=True)
    Gammas = [cp.Variable((m, m), nonneg=True) for _ in range(n_intervals)]

    lb = epsilon / m
    cons = []

    # Row sums = 1 and lower bound
    for i in range(n_times):
        cons.append(cp.sum(P[i]) == 1.0)
        cons.append(P[i] >= lb)

    # Martingale coupling constraints for each interval
    for idx in range(n_intervals):
        G = Gammas[idx]
        # Source marginal: sum_k Gamma_{jk} = P[i, j]
        cons.append(cp.sum(G, axis=1) == P[idx])
        # Target marginal: sum_j Gamma_{jk} = P[i+1, k]
        cons.append(cp.sum(G, axis=0) == P[idx + 1])
        # Martingale condition: sum_k Gamma_{jk} * X_hat[i+1, k] = P[i,j] * X_hat[i,j]
        for j in range(m):
            cons.append(
                G[j] @ X_hat[idx + 1] == P[idx, j] * X_hat[idx, j]
            )

    # Optional payoff constraints
    if payoff_constraints:
        for (i, phi_values, c) in payoff_constraints:
            phi = np.asarray(phi_values, dtype=float)
            cons.append(P[i] @ phi == c)

    obj = cp.Minimize(cp.sum_squares(P - P_hat))
    prob = cp.Problem(obj, cons)

    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
    except cp.SolverError:
        prob.solve(solver=cp.SCS, verbose=False)

    if prob.status in ("optimal", "optimal_inaccurate"):
        P_proj = np.array(P.value)
        Gamma_list = [np.array(G.value) for G in Gammas]
        return P_proj, Gamma_list, "optimal"

    return P_hat.copy(), [np.zeros((m, m)) for _ in range(n_intervals)], "infeasible"


def check_feasibility(
    P: np.ndarray,
    X_hat: np.ndarray,
    epsilon: float = 1e-6,
    tol: float = 1e-5,
) -> dict:
    """Check all feasibility conditions for P.

    Parameters
    ----------
    P:
        Weight matrix of shape (n_times, m).
    X_hat:
        Support grid of shape (n_times, m).
    epsilon:
        Interior buffer threshold.
    tol:
        Numerical tolerance for equality checks.

    Returns
    -------
    dict
        Keys: 'nonneg', 'row_sums', 'convex_order', 'overall', 'residuals'.
    """
    n_times, m = X_hat.shape
    lb = epsilon / m

    nonneg_ok = bool(np.all(P >= lb - tol))
    row_sums = P.sum(axis=1)
    rowsum_ok = bool(np.all(np.abs(row_sums - 1.0) <= tol))

    # Check convex-order via a small LP for each interval
    convex_order_ok = True
    for idx in range(n_times - 1):
        mu_w = P[idx]
        nu_w = P[idx + 1]
        x_sup = X_hat[idx]
        y_sup = X_hat[idx + 1]
        ok = _check_martingale_coupling_lp(mu_w, nu_w, x_sup, y_sup, tol)
        if not ok:
            convex_order_ok = False
            break

    overall = nonneg_ok and rowsum_ok and convex_order_ok
    residuals = {
        "max_nonneg_violation": float(np.maximum(lb - P, 0).max()),
        "max_rowsum_residual": float(np.abs(row_sums - 1.0).max()),
        "row_sums": row_sums,
    }
    return {
        "nonneg": nonneg_ok,
        "row_sums": rowsum_ok,
        "convex_order": convex_order_ok,
        "overall": overall,
        "residuals": residuals,
    }


def _check_martingale_coupling_lp(
    mu_w: np.ndarray,
    nu_w: np.ndarray,
    x_sup: np.ndarray,
    y_sup: np.ndarray,
    tol: float = 1e-5,
) -> bool:
    """Check if a martingale coupling exists between discrete measures mu and nu.

    Uses a small LP via cvxpy.

    Parameters
    ----------
    mu_w, nu_w:
        Probability weights for source and target.
    x_sup, y_sup:
        Support atoms for source and target.
    tol:
        Feasibility tolerance.

    Returns
    -------
    bool
    """
    m_mu = len(mu_w)
    m_nu = len(nu_w)
    G = cp.Variable((m_mu, m_nu), nonneg=True)
    cons = [
        cp.sum(G, axis=1) == mu_w,
        cp.sum(G, axis=0) == nu_w,
    ]
    for j in range(m_mu):
        cons.append(G[j] @ y_sup == mu_w[j] * x_sup[j])

    prob = cp.Problem(cp.Minimize(0), cons)
    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
    except cp.SolverError:
        prob.solve(solver=cp.SCS, verbose=False)

    return prob.status in ("optimal", "optimal_inaccurate")


def project_onto_feasible(
    P_hat: np.ndarray,
    X_hat: np.ndarray,
    epsilon: float = 1e-6,
    payoff_constraints: Optional[list] = None,
) -> np.ndarray:
    """Project P_hat onto K^epsilon.

    Parameters
    ----------
    P_hat:
        Weight matrix of shape (n_times, m).
    X_hat:
        Support grid of shape (n_times, m).
    epsilon:
        Interior buffer.
    payoff_constraints:
        Optional list of (i, phi_values, c) tuples.

    Returns
    -------
    np.ndarray
        Projected weight matrix of shape (n_times, m).
    """
    P_proj, _, _ = build_feasible_p_cvxpy(P_hat, X_hat, epsilon, payoff_constraints)
    return P_proj


def initialize_feasible_point(
    X_hat: np.ndarray,
    epsilon: float = 1e-6,
    seed: int = 0,
) -> np.ndarray:
    """Construct a feasible P by perturbing uniform weights and projecting.

    Parameters
    ----------
    X_hat:
        Support grid of shape (n_times, m).
    epsilon:
        Interior buffer.
    seed:
        Random seed for perturbation.

    Returns
    -------
    np.ndarray
        Feasible weight matrix of shape (n_times, m).
    """
    n_times, m = X_hat.shape
    rng = np.random.default_rng(seed)
    P_hat = np.ones((n_times, m)) / m
    noise = rng.uniform(-0.5 / m, 0.5 / m, size=(n_times, m))
    P_hat = P_hat + noise
    # Clip and renormalise rows
    P_hat = np.maximum(P_hat, epsilon / m)
    P_hat = P_hat / P_hat.sum(axis=1, keepdims=True)
    return project_onto_feasible(P_hat, X_hat, epsilon)


def compute_payoff_residuals(
    P: np.ndarray,
    X_hat: np.ndarray,
    payoff_constraints: list,
) -> np.ndarray:
    """Compute residual vector for payoff constraints.

    For each (i, phi_values, c): residual = sum_j P[i,j] * phi_values[j] - c.

    Parameters
    ----------
    P:
        Weight matrix of shape (n_times, m).
    X_hat:
        Support grid (unused here but kept for API consistency).
    payoff_constraints:
        List of (i, phi_values, c) tuples.

    Returns
    -------
    np.ndarray
        Residual array of shape (len(payoff_constraints),).
    """
    residuals = []
    for (i, phi_values, c) in payoff_constraints:
        phi = np.asarray(phi_values, dtype=float)
        residuals.append(float(P[i] @ phi - c))
    return np.array(residuals)
