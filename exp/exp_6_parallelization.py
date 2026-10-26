"""
exp_6_parallelization.py
========================
Experiment 6: Parallelisation, chain decomposition, and kernel rescaling.

Three sub-experiments:
  A. Parallelism test  – compare serial vs parallel dual solves.
  B. Decomposition test – verify additive decomposability at a fixed middle
     marginal.
  C. Kernel rescaling test – verify the WT^q scaling identity:
     WT^{(s*Id)_# q}((s*Id)_# mu, (s*Id)_# nu) = s^2 * WT^q(mu, nu).
"""

import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src import one_step_dual, reference_model
from src.constraints import initialize_feasible_point
from src.outer_solver import solve_outer_optimization
from src.supports import build_quantile_support

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def compute_chain_wt(X_hat: np.ndarray, P: np.ndarray, kernel_vars: np.ndarray) -> float:
    """Sum WT values for all intervals given X_hat, P, kernel_vars."""
    n_intervals = len(kernel_vars)
    total = 0.0
    for i in range(n_intervals):
        wt = one_step_dual.compute_wt_value(
            x_support=X_hat[i],
            mu_weights=P[i],
            y_support=X_hat[i + 1],
            nu_weights=P[i + 1],
            kernel_var=kernel_vars[i],
        )
        total += wt
    return total


def run_parallelism_test(
    X_hat: np.ndarray,
    sigma0: float,
    times: np.ndarray,
    P_init: np.ndarray,
    epsilon: float,
    max_iter: int,
) -> dict:
    """Run serial and parallel outer solves and compare results."""
    tau0 = 0.3

    # Serial
    t0 = time.perf_counter()
    res_serial = solve_outer_optimization(
        X_hat, sigma0, times, P_init.copy(),
        epsilon=epsilon, max_iter=max_iter, tau0=tau0,
        parallel=False, verbose=False,
    )
    T_serial = time.perf_counter() - t0
    P_serial = res_serial["P_optimal"]

    # Parallel, 2 workers
    t0 = time.perf_counter()
    res_par2 = solve_outer_optimization(
        X_hat, sigma0, times, P_init.copy(),
        epsilon=epsilon, max_iter=max_iter, tau0=tau0,
        parallel=True, n_workers=2, verbose=False,
    )
    T_par2 = time.perf_counter() - t0
    P_par2 = res_par2["P_optimal"]

    # Parallel, 4 workers
    t0 = time.perf_counter()
    res_par4 = solve_outer_optimization(
        X_hat, sigma0, times, P_init.copy(),
        epsilon=epsilon, max_iter=max_iter, tau0=tau0,
        parallel=True, n_workers=4, verbose=False,
    )
    T_par4 = time.perf_counter() - t0
    P_par4 = res_par4["P_optimal"]

    diff_par2 = float(np.linalg.norm(P_serial - P_par2, "fro"))
    diff_par4 = float(np.linalg.norm(P_serial - P_par4, "fro"))
    speedup_2 = T_serial / max(T_par2, 1e-9)
    speedup_4 = T_serial / max(T_par4, 1e-9)

    print(f"  Serial time  : {T_serial:.3f}s")
    print(f"  Parallel 2w  : {T_par2:.3f}s  speedup={speedup_2:.2f}x  ||diff||={diff_par2:.2e}")
    print(f"  Parallel 4w  : {T_par4:.3f}s  speedup={speedup_4:.2f}x  ||diff||={diff_par4:.2e}")

    return {
        "T_serial": T_serial,
        "T_par2": T_par2,
        "T_par4": T_par4,
        "speedup_2": speedup_2,
        "speedup_4": speedup_4,
        "diff_par2": diff_par2,
        "diff_par4": diff_par4,
        "F_serial": res_serial["final_objective"],
        "F_par2": res_par2["final_objective"],
        "F_par4": res_par4["final_objective"],
        "P_serial": P_serial,
        "res_serial": res_serial,
    }


def run_decomposition_test(
    X_hat: np.ndarray,
    sigma0: float,
    times: np.ndarray,
    P_serial: np.ndarray,
    j_mid: int,
) -> dict:
    """Verify additive chain decomposition at fixed middle marginal.

    With P fixed to the optimal full-chain solution, the total WT cost
    equals the sum of the left-subchain and right-subchain WT costs.
    """
    n_times = X_hat.shape[0]
    n_intervals = n_times - 1
    kernel_vars = np.array([
        reference_model.kernel_variance(times[i], times[i + 1], sigma0)
        for i in range(n_intervals)
    ])

    # Full chain F using P_serial (direct recomputation)
    F_full = compute_chain_wt(X_hat, P_serial, kernel_vars)

    # Left subchain: intervals 0..j_mid-1  (time indices 0..j_mid)
    X_hat_left = X_hat[:j_mid + 1]
    P_left = P_serial[:j_mid + 1]
    kv_left = kernel_vars[:j_mid]
    F_left = compute_chain_wt(X_hat_left, P_left, kv_left)

    # Right subchain: intervals j_mid..n_intervals-1  (time indices j_mid..n_times-1)
    X_hat_right = X_hat[j_mid:]
    P_right = P_serial[j_mid:]
    kv_right = kernel_vars[j_mid:]
    F_right = compute_chain_wt(X_hat_right, P_right, kv_right)

    F_split = F_left + F_right
    discrepancy = abs(F_split - F_full)
    rel_discrepancy = discrepancy / (abs(F_full) + 1e-12)

    print(f"  F_full      = {F_full:.6f}")
    print(f"  F_left      = {F_left:.6f}")
    print(f"  F_right     = {F_right:.6f}")
    print(f"  F_split     = {F_split:.6f}")
    print(f"  |F_split - F_full| = {discrepancy:.2e}  (rel: {rel_discrepancy:.2e})")

    return {
        "j_mid": j_mid,
        "F_full": F_full,
        "F_left": F_left,
        "F_right": F_right,
        "F_split": F_split,
        "discrepancy": discrepancy,
        "rel_discrepancy": rel_discrepancy,
    }


def run_kernel_rescaling_test(
    X_hat: np.ndarray,
    sigma0: float,
    times: np.ndarray,
    P_serial: np.ndarray,
    interval_idx: int = 0,
    scale_factor: float = 2.0,
) -> dict:
    """Verify the WT^q scaling identity under kernel rescaling.

    For s > 0:
        WT^{(s*Id)_# q}((s*Id)_# mu, (s*Id)_# nu) = s^2 * WT^q(mu, nu)

    We check this for one interval by rescaling support points and kernel var
    by s and s^2 respectively, then comparing WT_rescaled with s^2 * WT_orig.
    """
    i = interval_idx
    s = scale_factor

    x_sup = X_hat[i]
    y_sup = X_hat[i + 1]
    mu_w = P_serial[i]
    nu_w = P_serial[i + 1]
    h = times[i + 1] - times[i]
    kvar_orig = sigma0 ** 2 * h

    # Original WT value
    wt_orig = one_step_dual.compute_wt_value(x_sup, mu_w, y_sup, nu_w, kvar_orig)

    # Rescaled: x -> s*x, y -> s*y, kvar -> s^2 * kvar
    x_sup_r = s * x_sup
    y_sup_r = s * y_sup
    kvar_r = s ** 2 * kvar_orig

    wt_rescaled = one_step_dual.compute_wt_value(x_sup_r, mu_w, y_sup_r, nu_w, kvar_r)

    expected_rescaled = s ** 2 * wt_orig
    discrepancy = abs(wt_rescaled - expected_rescaled)
    rel_discrepancy = discrepancy / (abs(expected_rescaled) + 1e-12)

    print(f"  WT_orig            = {wt_orig:.6f}")
    print(f"  WT_rescaled        = {wt_rescaled:.6f}")
    print(f"  s^2 * WT_orig      = {expected_rescaled:.6f}")
    print(f"  |WT_rescaled - s^2*WT_orig| = {discrepancy:.2e}  (rel: {rel_discrepancy:.2e})")

    return {
        "interval_idx": interval_idx,
        "scale_factor": s,
        "wt_orig": wt_orig,
        "wt_rescaled": wt_rescaled,
        "expected_rescaled": expected_rescaled,
        "discrepancy": discrepancy,
        "rel_discrepancy": rel_discrepancy,
    }


def main():
    sigma0 = 0.3
    times = np.linspace(0, 1, 5)   # 4 intervals, 5 time points
    m = 8
    epsilon = 1e-5
    max_iter = 15

    # Build support and initial point
    X_hat = build_quantile_support(len(times), m, sigma0, times)
    P_init = initialize_feasible_point(X_hat, epsilon=epsilon, seed=0)

    # ------------------------------------------------------------------ #
    # A. PARALLELISM TEST                                                 #
    # ------------------------------------------------------------------ #
    print("\n=== A. Parallelism Test ===")
    par_results = run_parallelism_test(X_hat, sigma0, times, P_init, epsilon, max_iter)
    P_serial = par_results["P_serial"]

    # ------------------------------------------------------------------ #
    # B. DECOMPOSITION TEST                                               #
    # ------------------------------------------------------------------ #
    print("\n=== B. Decomposition Test (j_mid=2) ===")
    dec_results = run_decomposition_test(X_hat, sigma0, times, P_serial, j_mid=2)

    # ------------------------------------------------------------------ #
    # C. KERNEL RESCALING TEST                                            #
    # ------------------------------------------------------------------ #
    print("\n=== C. Kernel Rescaling Test (interval 0, s=2.0) ===")
    rescale_results = run_kernel_rescaling_test(
        X_hat, sigma0, times, P_serial,
        interval_idx=0, scale_factor=2.0,
    )

    # ------------------------------------------------------------------ #
    # PLOT                                                                #
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Panel A: serial vs parallel objective histories
    axes[0].plot(par_results["res_serial"]["F_history"], label="Serial", alpha=0.8)
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("F(P)")
    axes[0].set_title("A: Objective history (serial)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Panel B: decomposition bar chart
    labels_b = ["F_full", "F_left", "F_right", "F_split"]
    values_b = [
        dec_results["F_full"],
        dec_results["F_left"],
        dec_results["F_right"],
        dec_results["F_split"],
    ]
    axes[1].bar(labels_b, values_b, color=["steelblue", "salmon", "mediumseagreen", "darkorange"])
    axes[1].set_ylabel("WT value")
    axes[1].set_title("B: Decomposition test (j_mid=2)")
    axes[1].grid(True, alpha=0.3, axis="y")

    # Panel C: rescaling bar chart
    labels_c = ["WT_orig", "WT_rescaled", "s²·WT_orig"]
    values_c = [
        rescale_results["wt_orig"],
        rescale_results["wt_rescaled"],
        rescale_results["expected_rescaled"],
    ]
    axes[2].bar(labels_c, values_c, color=["steelblue", "salmon", "mediumseagreen"])
    axes[2].set_ylabel("WT value")
    axes[2].set_title(f"C: Kernel rescaling (s={rescale_results['scale_factor']})")
    axes[2].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(os.path.join(RESULTS_DIR, "exp_6_parallel.png"), dpi=100)
    plt.close()

    # Save results (strip non-serialisable arrays)
    save_par = {k: v for k, v in par_results.items()
                if not isinstance(v, (np.ndarray, dict))}
    results = {
        "parallelism": save_par,
        "decomposition": dec_results,
        "kernel_rescaling": rescale_results,
    }
    with open(os.path.join(RESULTS_DIR, "exp_6_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\nExp 6 complete. Results saved to results/exp_6_results.json")
    return results


if __name__ == "__main__":
    main()
