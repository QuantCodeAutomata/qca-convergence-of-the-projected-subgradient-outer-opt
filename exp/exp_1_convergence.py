"""
exp_1_convergence.py
====================
Experiment 1: Convergence of the projected subgradient method.

Tests convergence from two different feasible initializations and compares
serial vs parallel execution for the outer optimisation loop.
"""

import json
import os
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src import constraints, diagnostics, one_step_dual, outer_solver, reference_model, supports

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ------------------------------------------------------------------ setup
    sigma0 = 0.3
    x0 = 0.0
    n_intervals = 3
    n_times = n_intervals + 1          # 4 time points: 0, 1/3, 2/3, 1
    times = np.linspace(0.0, 1.0, n_times)
    m = 8
    epsilon = 1e-5
    max_iter = 20
    tau0 = 0.3
    n_quad = 16

    print("=== Experiment 1: Projected Subgradient Convergence ===")
    print(f"sigma0={sigma0}, n_intervals={n_intervals}, m={m}, "
          f"epsilon={epsilon}, max_iter={max_iter}, tau0={tau0}")
    print(f"times = {times}")

    summary = {
        "sigma0": sigma0, "n_intervals": n_intervals, "m": m,
        "epsilon": epsilon, "max_iter": max_iter, "tau0": tau0,
        "times": times.tolist(),
    }

    try:
        # -------------------------------------------------------- support grid
        X_hat = supports.build_quantile_support(
            n_times=n_times, m=m, sigma0=sigma0, times=times, x0=x0
        )
        print(f"\nX_hat shape: {X_hat.shape}")

        nesting_ok = supports.check_nesting_condition(X_hat)
        nesting_margin = supports.compute_nesting_margin(X_hat)
        print(f"Nesting satisfied: {nesting_ok},  min margin = {nesting_margin:.4e}")
        summary["nesting_ok"] = nesting_ok
        summary["nesting_margin"] = float(nesting_margin)

        # -------------------------------------------------- feasible starting points
        print("\nInitialising feasible starting points ...")
        P0 = constraints.initialize_feasible_point(X_hat, epsilon=epsilon, seed=0)
        P1 = constraints.initialize_feasible_point(X_hat, epsilon=epsilon, seed=42)
        print(f"P0 row sums: {P0.sum(axis=1).round(6)}")
        print(f"P1 row sums: {P1.sum(axis=1).round(6)}")

        # ------------------------------------------------ serial run from P0 (seed=0)
        print("\n--- Serial run, seed=0 ---")
        t_start = time.time()
        result_s0 = outer_solver.solve_outer_optimization(
            X_hat=X_hat, sigma0=sigma0, times=times, P_init=P0,
            epsilon=epsilon, max_iter=max_iter, schedule="harmonic",
            tau0=tau0, verbose=True, parallel=False, n_quad=n_quad,
        )
        t_s0 = time.time() - t_start
        print(f"F={result_s0['final_objective']:.6f}  "
              f"iter={result_s0['n_iter']}  "
              f"converged={result_s0['converged']}  "
              f"time={t_s0:.2f}s")

        # ------------------------------------------------ serial run from P1 (seed=42)
        print("\n--- Serial run, seed=42 ---")
        t_start = time.time()
        result_s1 = outer_solver.solve_outer_optimization(
            X_hat=X_hat, sigma0=sigma0, times=times, P_init=P1,
            epsilon=epsilon, max_iter=max_iter, schedule="harmonic",
            tau0=tau0, verbose=True, parallel=False, n_quad=n_quad,
        )
        t_s1 = time.time() - t_start
        print(f"F={result_s1['final_objective']:.6f}  "
              f"iter={result_s1['n_iter']}  "
              f"converged={result_s1['converged']}  "
              f"time={t_s1:.2f}s")

        # ------------------------------------------------ parallel run from P0
        print("\n--- Parallel run, seed=0 ---")
        t_start = time.time()
        result_par = outer_solver.solve_outer_optimization(
            X_hat=X_hat, sigma0=sigma0, times=times, P_init=P0,
            epsilon=epsilon, max_iter=max_iter, schedule="harmonic",
            tau0=tau0, verbose=False, parallel=True, n_quad=n_quad,
        )
        t_par = time.time() - t_start
        print(f"F={result_par['final_objective']:.6f}  "
              f"iter={result_par['n_iter']}  "
              f"converged={result_par['converged']}  "
              f"time={t_par:.2f}s")

        # --------------------------------------------------- comparisons
        P_diff_sp = float(np.linalg.norm(
            result_s0["P_optimal"] - result_par["P_optimal"], "fro"
        ))
        F_diff_sp = abs(result_s0["final_objective"] - result_par["final_objective"])

        P_diff_ii = float(np.linalg.norm(
            result_s0["P_optimal"] - result_s1["P_optimal"], "fro"
        ))
        F_diff_ii = abs(result_s0["final_objective"] - result_s1["final_objective"])

        print(f"\nSerial vs Parallel  ||ΔP||_F={P_diff_sp:.4e}  |ΔF|={F_diff_sp:.4e}")
        print(f"Init0 vs Init42     ||ΔP||_F={P_diff_ii:.4e}  |ΔF|={F_diff_ii:.4e}")

        # ------------------------------------------- feasibility residuals (seed=0)
        feas = diagnostics.compute_feasibility_residuals(result_s0["P_optimal"], X_hat)
        print(f"\nFeasibility (seed=0 final P):")
        print(f"  max nonneg violation : {feas['max_nonneg_violation']:.4e}")
        print(f"  max row-sum residual : {feas['max_rowsum_residual']:.4e}")

        # ------------------------------------------------------- convergence plots
        result_s0["seed"] = 0
        result_s1["seed"] = 42
        diagnostics.plot_convergence(
            result_s0,
            title="Exp 1: Convergence (seed=0, serial)",
            save_path=os.path.join(RESULTS_DIR, "exp_1_convergence.png"),
        )
        diagnostics.plot_convergence(
            result_s1,
            title="Exp 1: Convergence (seed=42, serial)",
            save_path=os.path.join(RESULTS_DIR, "exp_1_convergence_seed42.png"),
        )
        print("Convergence plots saved.")

        # ------------------------------------------- multi-init comparison plot
        diagnostics.plot_multiple_initializations(
            [result_s0, result_s1],
            title="Exp 1: Objective from Multiple Initialisations",
            save_path=os.path.join(RESULTS_DIR, "exp_1_multi_init.png"),
        )
        print("Multi-init plot saved.")

        # ------------------------------------------------------ assemble summary
        summary.update({
            "serial_seed0": {
                "final_objective": result_s0["final_objective"],
                "n_iter": result_s0["n_iter"],
                "converged": result_s0["converged"],
                "runtime_s": t_s0,
                "F_history": result_s0["F_history"],
                "G_norm_history": result_s0["G_norm_history"],
                "step_norm_history": result_s0["step_norm_history"],
                "P_optimal": result_s0["P_optimal"].tolist(),
                "feasibility": {
                    "max_nonneg_violation": feas["max_nonneg_violation"],
                    "max_rowsum_residual": feas["max_rowsum_residual"],
                },
            },
            "serial_seed42": {
                "final_objective": result_s1["final_objective"],
                "n_iter": result_s1["n_iter"],
                "converged": result_s1["converged"],
                "runtime_s": t_s1,
                "F_history": result_s1["F_history"],
                "G_norm_history": result_s1["G_norm_history"],
                "step_norm_history": result_s1["step_norm_history"],
            },
            "parallel_seed0": {
                "final_objective": result_par["final_objective"],
                "n_iter": result_par["n_iter"],
                "converged": result_par["converged"],
                "runtime_s": t_par,
                "F_history": result_par["F_history"],
            },
            "comparison": {
                "serial_vs_parallel_P_diff_frob": P_diff_sp,
                "serial_vs_parallel_F_diff": F_diff_sp,
                "init_seed0_vs_seed42_P_diff_frob": P_diff_ii,
                "init_seed0_vs_seed42_F_diff": F_diff_ii,
            },
        })

    except Exception as exc:
        print(f"\nError during experiment: {exc}")
        traceback.print_exc()
        summary["error"] = str(exc)

    # ------------------------------------------------------------ save JSON
    json_path = os.path.join(RESULTS_DIR, "exp_1_results.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, cls=NumpyEncoder)
    print(f"\nResults saved to {json_path}")

    # -------------------------------------------------------------- summary
    print("\n=== Summary ===")
    if "serial_seed0" in summary:
        s0 = summary["serial_seed0"]
        s1 = summary["serial_seed42"]
        sp = summary["parallel_seed0"]
        cmp = summary["comparison"]
        print(f"  Serial  seed=0  : F={s0['final_objective']:.6f}  "
              f"iter={s0['n_iter']}  converged={s0['converged']}  "
              f"time={s0['runtime_s']:.1f}s")
        print(f"  Serial  seed=42 : F={s1['final_objective']:.6f}  "
              f"iter={s1['n_iter']}  converged={s1['converged']}  "
              f"time={s1['runtime_s']:.1f}s")
        print(f"  Parallel seed=0 : F={sp['final_objective']:.6f}  "
              f"iter={sp['n_iter']}  converged={sp['converged']}  "
              f"time={sp['runtime_s']:.1f}s")
        print(f"  ||ΔP|| serial vs parallel : {cmp['serial_vs_parallel_P_diff_frob']:.4e}")
        print(f"  ||ΔP|| seed0 vs seed42   : {cmp['init_seed0_vs_seed42_P_diff_frob']:.4e}")
        feas = s0["feasibility"]
        print(f"  Feasibility (seed=0): nonneg={feas['max_nonneg_violation']:.2e}  "
              f"rowsum={feas['max_rowsum_residual']:.2e}")
    if "error" in summary:
        print(f"  ERROR: {summary['error']}")


if __name__ == "__main__":
    main()
