"""
exp_4_partial_calibration.py
============================
Experiment 4: Calibration to partial (payoff) constraints.

Tests adding exact call-price equality constraints derived from a known
feasible discrete reference marginal (seed=1) and optimising from a
different initialisation (seed=0).  This guarantees exact feasibility
as required by the paper (Section 4, direct partial-information approach).

The key message: the optimisation fits call-price constraints DIRECTLY from
the weight representation, without reconstructing full marginals.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.constraints import initialize_feasible_point
from src.outer_solver import solve_outer_optimization
from src.supports import build_quantile_support

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def call_prices_from_discrete(
    weights: np.ndarray, atoms: np.ndarray, strikes: list
) -> list:
    """Compute call prices E[(X-K)^+] under a discrete measure.

    Parameters
    ----------
    weights:
        Probability weights of shape (m,).
    atoms:
        Support atoms of shape (m,).
    strikes:
        List of strike values K.

    Returns
    -------
    list
        Call price for each strike (guaranteed achievable by `weights`).
    """
    return [float(weights @ np.maximum(atoms - K, 0.0)) for K in strikes]


def build_call_payoff_constraints(
    X_hat: np.ndarray, time_idx: int, strikes: list, call_prices: list
) -> tuple:
    """Build (time_idx, phi_values, c) tuples and payoff vectors.

    Parameters
    ----------
    X_hat:
        Support grid of shape (n_times, m).
    time_idx:
        Marginal index at which constraints are imposed.
    strikes:
        List of strikes K_h.
    call_prices:
        Corresponding target prices c_h.

    Returns
    -------
    (constraints_list, phi_list)
    """
    constraints_list = []
    phi_list = []
    for K, c_K in zip(strikes, call_prices):
        phi_K = np.maximum(X_hat[time_idx] - K, 0.0)
        phi_list.append(phi_K)
        constraints_list.append((time_idx, phi_K, c_K))
    return constraints_list, phi_list


def evaluate_call_prices(
    P: np.ndarray, time_idx: int, phi_list: list
) -> list:
    """Compute achieved call prices sum_j P[time_idx, j] * phi_j."""
    return [float(np.dot(P[time_idx], phi)) for phi in phi_list]


def main() -> dict:
    print("=== Experiment 4: Partial Calibration to Call-Price Constraints ===")
    sigma0 = 0.3
    times = np.array([0.0, 0.5, 1.0])
    m = 8
    epsilon = 1e-5
    max_iter = 15
    tau0 = 0.3
    n_quad = 16

    # 1. Build support grid
    X_hat = build_quantile_support(3, m, sigma0, times)
    print(f"X_hat[2] = {X_hat[2].round(4)}")

    # 2. Reference feasible P (seed=1) — used ONLY to define target call prices.
    #    This guarantees exact feasibility: P_ref achieves these prices by construction.
    P_ref = initialize_feasible_point(X_hat, epsilon=epsilon, seed=1)

    # 3. Use strikes that lie strictly inside the support range so call-price
    #    payoffs are genuinely informative (not identically 0 or 1).
    lo_sup = float(X_hat[2].min())
    hi_sup = float(X_hat[2].max())
    # Four interior strikes spread across the support
    strikes = list(np.linspace(lo_sup * 0.5, hi_sup * 0.5, 4))
    c_targets = call_prices_from_discrete(P_ref[2], X_hat[2], strikes)
    print(f"Strikes         : {[f'{K:.4f}' for K in strikes]}")
    print(f"Target call prices: {[f'{c:.6f}' for c in c_targets]}")

    # 4. Payoff constraints as (time_idx, phi_values, c) tuples
    payoff_constraints, phi_list = build_call_payoff_constraints(
        X_hat, 2, strikes, c_targets
    )

    # 5. Solve WITH payoff constraints — from a DIFFERENT initialisation (seed=0)
    P_init0 = initialize_feasible_point(X_hat, epsilon=epsilon, seed=0)
    result_con = solve_outer_optimization(
        X_hat, sigma0, times, P_init0,
        epsilon=epsilon, max_iter=max_iter, tau0=tau0,
        payoff_constraints=payoff_constraints, verbose=False, n_quad=n_quad,
    )
    P_opt_con = result_con["P_optimal"]

    # 6. Solve WITHOUT payoff constraints — same initialisation
    P_init0b = initialize_feasible_point(X_hat, epsilon=epsilon, seed=0)
    result_uncon = solve_outer_optimization(
        X_hat, sigma0, times, P_init0b,
        epsilon=epsilon, max_iter=max_iter, tau0=tau0,
        verbose=False, n_quad=n_quad,
    )
    P_opt_uncon = result_uncon["P_optimal"]

    # 7. Calibration quality
    achieved_con   = evaluate_call_prices(P_opt_con,   2, phi_list)
    achieved_uncon = evaluate_call_prices(P_opt_uncon, 2, phi_list)
    residuals_con   = [a - c for a, c in zip(achieved_con,   c_targets)]
    residuals_uncon = [a - c for a, c in zip(achieved_uncon, c_targets)]

    F_con   = result_con["final_objective"]
    F_uncon = result_uncon["final_objective"]
    max_res_con   = max(abs(r) for r in residuals_con)
    max_res_uncon = max(abs(r) for r in residuals_uncon)

    print(f"\nF_constrained   = {F_con:.6f}")
    print(f"F_unconstrained = {F_uncon:.6f}")
    print(f"Max |residual| constrained  : {max_res_con:.6e}")
    print(f"Max |residual| unconstrained: {max_res_uncon:.6e}")

    # 8. Strike-density sensitivity: 2-strike subset (coarser info)
    strikes_2 = strikes[:2]
    c_targets_2 = c_targets[:2]
    pc_2, phi_list_2 = build_call_payoff_constraints(X_hat, 2, strikes_2, c_targets_2)
    P_init2 = initialize_feasible_point(X_hat, epsilon=epsilon, seed=0)
    result_2 = solve_outer_optimization(
        X_hat, sigma0, times, P_init2,
        epsilon=epsilon, max_iter=max_iter, tau0=tau0,
        payoff_constraints=pc_2, verbose=False, n_quad=n_quad,
    )
    P_opt_2   = result_2["P_optimal"]
    achieved_2   = evaluate_call_prices(P_opt_2,   2, phi_list)
    residuals_2  = [a - c for a, c in zip(achieved_2, c_targets)]

    print(f"\n--- Strike density comparison (2 vs 4 strikes) ---")
    print(f"  4 strikes max|resid|: {max_res_con:.2e}   F={F_con:.6f}")
    print(f"  2 strikes max|resid|: {max(abs(r) for r in residuals_2):.2e}   "
          f"F={result_2['final_objective']:.6f}")

    # 9. Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    bar_width = 0.27
    x_idx = np.arange(len(strikes))
    axes[0].bar(x_idx - bar_width, np.abs(residuals_con),   bar_width,
                label="Constrained (4 strikes)", alpha=0.8, color="steelblue")
    axes[0].bar(x_idx,             np.abs(residuals_uncon), bar_width,
                label="Unconstrained",          alpha=0.8, color="coral")
    axes[0].bar(x_idx + bar_width, np.abs(residuals_2),     bar_width,
                label="Constrained (2 strikes)", alpha=0.8, color="seagreen")
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels([f"{K:.3f}" for K in strikes])
    axes[0].set_xlabel("Strike K")
    axes[0].set_ylabel("|Call-price residual|")
    axes[0].set_title("Exp 4 – Partial Calibration Residuals")
    axes[0].legend(fontsize=8)

    axes[1].bar(np.arange(m) - bar_width / 2, P_opt_con[2],   bar_width,
                label="Constrained (4 strikes)", alpha=0.8, color="steelblue")
    axes[1].bar(np.arange(m) + bar_width / 2, P_opt_uncon[2], bar_width,
                label="Unconstrained",          alpha=0.5, color="coral")
    axes[1].axhline(1.0 / m, color="k", linestyle="--", linewidth=0.8,
                    label=f"Uniform (1/m={1/m:.3f})")
    axes[1].set_xlabel("Atom index j")
    axes[1].set_ylabel("Weight")
    axes[1].set_title("Recovered marginal at t=1")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(RESULTS_DIR, "exp_4_calibration.png"), dpi=100)
    plt.close()
    print("\nPlot saved.")

    # 10. Save results
    results = {
        "strikes": strikes,
        "c_targets": c_targets,
        "achieved_constrained": achieved_con,
        "achieved_unconstrained": achieved_uncon,
        "residuals_constrained": residuals_con,
        "residuals_unconstrained": residuals_uncon,
        "F_constrained": F_con,
        "F_unconstrained": F_uncon,
        "strikes_2": strikes_2,
        "c_targets_2": c_targets_2,
        "achieved_2strike": achieved_2,
        "residuals_2strike": residuals_2,
        "F_2strikes": result_2["final_objective"],
        "support_range": [lo_sup, hi_sup],
        "feasibility": {
            "max_res_constrained": max_res_con,
            "max_res_unconstrained": max_res_uncon,
        },
    }
    with open(os.path.join(RESULTS_DIR, "exp_4_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("Exp 4 complete. Results saved to results/exp_4_results.json")
    return results


if __name__ == "__main__":
    main()
