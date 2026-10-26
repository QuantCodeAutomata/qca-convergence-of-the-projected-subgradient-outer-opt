"""
exp_5_relaxed_calibration.py
============================
Experiment 5: Relaxed/penalised calibration with inconsistent constraints.

Instead of hard equality constraints, a soft L1 penalty term is added to the
outer objective:

    F_tilde(P) + lambda * sum_K |f(P)_K - c_K^noisy|

where f(P)_K = sum_j P[2,j] * max(X_hat[2,j] - K, 0).

A sweep over lambda values traces the trade-off curve between WT distance
and calibration fit.
"""

import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src import one_step_dual, reference_model
from src.constraints import initialize_feasible_point, project_onto_feasible
from src.outer_solver import step_size_schedule
from src.supports import build_quantile_support

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def compute_call_prices(strikes: list, sigma0: float) -> np.ndarray:
    """Exact call prices from N(0, sigma0^2) via scipy."""
    prices = np.array([
        scipy.stats.norm.expect(
            lambda x, k=K: max(x - k, 0.0), loc=0.0, scale=sigma0
        )
        for K in strikes
    ])
    return prices


def compute_penalty_subgradient(
    P: np.ndarray,
    X_hat: np.ndarray,
    target_idx: int,
    phi_list: list,
    c_target_list: np.ndarray,
    lambda_val: float,
) -> np.ndarray:
    """Compute the penalty subgradient of lambda * sum_K |f(P)_K - c_K| w.r.t. P.

    For each strike K:
        f(P)_K = sum_j P[target_idx, j] * phi_K[j]
        d/d P[target_idx, j] = lambda * sign(f(P)_K - c_K) * phi_K[j]

    Parameters
    ----------
    P:
        Current weight matrix of shape (n_times, m).
    X_hat:
        Support grid (unused directly but kept for API consistency).
    target_idx:
        Row index in P where payoff constraints apply.
    phi_list:
        List of payoff arrays phi_K of shape (m,).
    c_target_list:
        Target prices array of shape (n_strikes,).
    lambda_val:
        Penalty coefficient.

    Returns
    -------
    np.ndarray
        Subgradient of shape (n_times, m), nonzero only at row target_idx.
    """
    n_times, m = P.shape
    G_pen = np.zeros((n_times, m))
    for phi_K, c_K in zip(phi_list, c_target_list):
        f_K = float(np.dot(P[target_idx], phi_K))
        sign_val = np.sign(f_K - c_K)
        G_pen[target_idx] += lambda_val * sign_val * phi_K
    return G_pen


def run_penalised_subgradient(
    X_hat: np.ndarray,
    sigma0: float,
    times: np.ndarray,
    P_init: np.ndarray,
    phi_list: list,
    c_target_list: np.ndarray,
    target_idx: int,
    lambda_val: float,
    epsilon: float = 1e-5,
    max_iter: int = 30,
    tau0: float = 0.3,
    n_quad: int = 32,
) -> dict:
    """Run projected subgradient with an added L1 penalty term.

    Parameters
    ----------
    X_hat:
        Support grid (n_times, m).
    sigma0:
        Constant volatility.
    times:
        Time grid.
    P_init:
        Feasible initial weight matrix.
    phi_list:
        Payoff arrays for each strike, each shape (m,).
    c_target_list:
        Noisy target prices.
    target_idx:
        Time index where payoffs apply.
    lambda_val:
        Penalty weight.
    epsilon, max_iter, tau0, n_quad:
        Solver hyper-parameters.

    Returns
    -------
    dict
        Keys: 'P_optimal', 'F_wt_history', 'F_penalty_history',
              'total_history', 'final_residuals'.
    """
    n_times, m = X_hat.shape
    n_intervals = n_times - 1
    kernel_vars = np.array([
        reference_model.kernel_variance(times[i], times[i + 1], sigma0)
        for i in range(n_intervals)
    ])

    P = P_init.copy()
    F_wt_history = []
    F_pen_history = []
    total_history = []

    for k in range(max_iter):
        # Solve one-step duals
        dual_solutions = [
            one_step_dual.optimize_dual_1d(
                x_support=X_hat[i],
                mu_weights=P[i],
                y_support=X_hat[i + 1],
                nu_weights=P[i + 1],
                kernel_var=kernel_vars[i],
                n_quad=n_quad,
            )
            for i in range(n_intervals)
        ]

        # WT objective
        F_wt = sum(sol["wt_value"] for sol in dual_solutions)

        # Penalty objective
        residuals = np.array([
            float(np.dot(P[target_idx], phi_K)) - c_K
            for phi_K, c_K in zip(phi_list, c_target_list)
        ])
        F_pen = lambda_val * float(np.sum(np.abs(residuals)))
        total_obj = F_wt + F_pen

        F_wt_history.append(F_wt)
        F_pen_history.append(F_pen)
        total_history.append(total_obj)

        # WT subgradient
        G_wt = one_step_dual.compute_outer_subgradient(
            x_support_list=[X_hat[i] for i in range(n_times)],
            y_support_list=[X_hat[i + 1] for i in range(n_intervals)],
            P=P,
            kernel_vars=kernel_vars,
            dual_solutions=dual_solutions,
            n_quad=n_quad,
        )

        # Penalty subgradient
        G_pen = compute_penalty_subgradient(
            P, X_hat, target_idx, phi_list, c_target_list, lambda_val
        )

        # Combined subgradient
        G_total = G_wt + G_pen

        # Step size and projected step
        tau_k = step_size_schedule(k, "harmonic", tau0)
        P = project_onto_feasible(P - tau_k * G_total, X_hat, epsilon)

    # Final residuals
    final_residuals = np.array([
        float(np.dot(P[target_idx], phi_K)) - c_K
        for phi_K, c_K in zip(phi_list, c_target_list)
    ])

    return {
        "P_optimal": P,
        "F_wt_history": F_wt_history,
        "F_penalty_history": F_pen_history,
        "total_history": total_history,
        "final_residuals": final_residuals.tolist(),
        "F_wt_final": F_wt_history[-1] if F_wt_history else float("nan"),
        "F_penalty_final": F_pen_history[-1] if F_pen_history else float("nan"),
    }


def main():
    sigma0 = 0.3
    times = np.array([0.0, 0.5, 1.0])
    m = 8
    epsilon = 1e-5
    max_iter = 15
    tau0 = 0.3
    n_quad = 16

    # 1. Build support
    X_hat = build_quantile_support(3, m, sigma0, times)

    # 2. Exact call prices
    strikes = [-0.5, -0.25, 0.0, 0.25, 0.5]
    c_true = compute_call_prices(strikes, sigma0)

    # Build payoff arrays
    phi_list = [np.maximum(X_hat[2] - K, 0.0) for K in strikes]

    # 3. Noisy prices: add uniform noise and slight convexity violation
    rng = np.random.default_rng(42)
    delta = 0.02
    noise = rng.uniform(-delta, delta, size=len(strikes))
    c_noisy = c_true + noise
    # Ensure some inconsistency: perturb middle strike slightly more
    c_noisy[2] += 0.015

    print(f"Exact call prices : {c_true}")
    print(f"Noisy call prices : {c_noisy}")

    # 4. Lambda sweep
    lambda_list = [0.01, 0.1, 1.0, 10.0, 100.0]
    records = []

    for lam in lambda_list:
        print(f"\nLambda = {lam:.2f}")
        P_init = initialize_feasible_point(X_hat, epsilon=epsilon, seed=0)
        res = run_penalised_subgradient(
            X_hat, sigma0, times, P_init,
            phi_list=phi_list,
            c_target_list=c_noisy,
            target_idx=2,
            lambda_val=lam,
            epsilon=epsilon,
            max_iter=max_iter,
            tau0=tau0,
            n_quad=n_quad,
        )
        total_residual = float(np.sum(np.abs(res["final_residuals"])))
        print(f"  F_wt={res['F_wt_final']:.4f}  F_pen={res['F_penalty_final']:.4f}"
              f"  |residuals|_1={total_residual:.4e}")
        records.append({
            "lambda": lam,
            "F_wt": res["F_wt_final"],
            "F_penalty": res["F_penalty_final"],
            "total_obj": res["F_wt_final"] + res["F_penalty_final"],
            "total_residual_L1": total_residual,
            "final_residuals": res["final_residuals"],
        })

    # 5. Plot lambda path
    lambdas = [r["lambda"] for r in records]
    F_wt_vals = [r["F_wt"] for r in records]
    F_pen_vals = [r["F_penalty"] for r in records]
    residuals_L1 = [r["total_residual_L1"] for r in records]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].semilogx(lambdas, F_wt_vals, "bo-")
    axes[0].set_xlabel("lambda")
    axes[0].set_ylabel("WT cost F_wt")
    axes[0].set_title("WT cost vs lambda")
    axes[0].grid(True, alpha=0.3)

    axes[1].semilogx(lambdas, F_pen_vals, "rs-")
    axes[1].set_xlabel("lambda")
    axes[1].set_ylabel("Penalty F_pen")
    axes[1].set_title("Penalty vs lambda")
    axes[1].grid(True, alpha=0.3)

    axes[2].semilogx(lambdas, residuals_L1, "g^-")
    axes[2].set_xlabel("lambda")
    axes[2].set_ylabel("|f(P) - c_noisy|_1")
    axes[2].set_title("Total L1 residual vs lambda")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(RESULTS_DIR, "exp_5_relaxed.png"), dpi=100)
    plt.close()

    # 6. Save results
    results = {
        "strikes": list(strikes),
        "c_true": c_true.tolist(),
        "c_noisy": c_noisy.tolist(),
        "lambda_list": lambda_list,
        "records": records,
    }
    with open(os.path.join(RESULTS_DIR, "exp_5_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\nExp 5 complete. Results saved to results/exp_5_results.json")
    return results


if __name__ == "__main__":
    main()
