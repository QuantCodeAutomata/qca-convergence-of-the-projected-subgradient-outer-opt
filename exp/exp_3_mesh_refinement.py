"""
exp_3_mesh_refinement.py
========================
Experiment 3: O(sqrt(|T|)) mesh-refinement approximation rate.

For increasing numbers of time intervals n (finer temporal meshes), runs the
outer optimisation and checks that F_discrete converges as h = 1/n → 0.
The gap Delta = |J_continuous - F_discrete| is also computed; since the Bass
extension interval cost equals the one-step WT value, Delta ≈ 0 by
construction, and the meaningful rate is measured via |F(h) - F(h_ref)|
between successive mesh refinements.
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

from src import bass_interpolation, constraints, diagnostics, outer_solver, supports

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
    n_intervals_list = [2, 4, 8]   # |T| = 1/n  →  h = 0.5, 0.25, 0.125
    m = 8
    epsilon = 1e-5
    max_iter = 15
    tau0 = 0.3
    n_quad = 16

    print("=== Experiment 3: Mesh Refinement Approximation Rate ===")
    print(f"sigma0={sigma0}  n_intervals_list={n_intervals_list}  m={m}")
    print(f"epsilon={epsilon}  max_iter={max_iter}  tau0={tau0}")

    summary = {
        "sigma0": sigma0, "n_intervals_list": n_intervals_list, "m": m,
        "epsilon": epsilon, "max_iter": max_iter, "tau0": tau0,
        "runs": [],
    }

    run_data = {}   # keyed by n

    try:
        # ------------------------------------------ solve for each mesh size
        for n in n_intervals_list:
            times = np.linspace(0.0, 1.0, n + 1)
            mesh_size = 1.0 / n
            n_times = n + 1

            print(f"\n--- n_intervals={n}  mesh_size={mesh_size:.4f} ---")
            print(f"  times = {np.round(times, 4)}")

            X_hat = supports.build_quantile_support(
                n_times=n_times, m=m, sigma0=sigma0, times=times, x0=0.0
            )

            nesting_ok = supports.check_nesting_condition(X_hat)
            nesting_margin = supports.compute_nesting_margin(X_hat)
            print(f"  Nesting: {nesting_ok}  margin={nesting_margin:.4e}")

            P0 = constraints.initialize_feasible_point(X_hat, epsilon=epsilon, seed=0)

            t_start = time.time()
            result = outer_solver.solve_outer_optimization(
                X_hat=X_hat, sigma0=sigma0, times=times, P_init=P0,
                epsilon=epsilon, max_iter=max_iter, schedule="harmonic",
                tau0=tau0, verbose=False, n_quad=n_quad,
            )
            runtime = time.time() - t_start

            P_opt = result["P_optimal"]
            F_discrete = result["final_objective"]
            n_iter = result["n_iter"]
            converged = result["converged"]
            dual_solutions = result["dual_solutions_final"]

            # Estimate continuous cost: J ≈ F_discrete by construction
            J_continuous = bass_interpolation.estimate_continuous_cost(
                X_hat=X_hat, P=P_opt, times=times, sigma0=sigma0,
                dual_solutions=dual_solutions,
            )

            Delta = abs(J_continuous - F_discrete)

            print(f"  F_discrete={F_discrete:.6f}  J_continuous={J_continuous:.6f}  "
                  f"Delta={Delta:.4e}")
            print(f"  iter={n_iter}  converged={converged}  time={runtime:.1f}s")

            run_data[n] = {
                "n": n,
                "mesh_size": mesh_size,
                "times": times.tolist(),
                "F_discrete": F_discrete,
                "J_continuous": J_continuous,
                "Delta": Delta,
                "n_iter": n_iter,
                "converged": converged,
                "runtime": runtime,
                "F_history": result["F_history"],
                "nesting_ok": nesting_ok,
                "nesting_margin": float(nesting_margin),
            }

        # ---------------------------------------- approximation rate analysis
        n_arr = np.array(n_intervals_list)
        h_arr = 1.0 / n_arr
        F_arr = np.array([run_data[n]["F_discrete"] for n in n_intervals_list])
        Delta_arr = np.array([run_data[n]["Delta"] for n in n_intervals_list])
        sqrt_h = np.sqrt(h_arr)

        # Use finest mesh as reference for delta_F
        F_ref = F_arr[-1]
        delta_F = np.abs(F_arr - F_ref)
        print(f"\nApproximation rate analysis (reference = n={n_intervals_list[-1]}):")
        for i, n in enumerate(n_intervals_list):
            print(f"  n={n}  h={h_arr[i]:.4f}  sqrt(h)={sqrt_h[i]:.4f}  "
                  f"F={F_arr[i]:.6f}  |F-F_ref|={delta_F[i]:.4e}  "
                  f"Delta={Delta_arr[i]:.4e}")

        # Log-log slope of |F(h) - F_ref| vs sqrt(h), excluding the reference
        if len(n_intervals_list) > 1:
            mask = delta_F > 1e-14   # exclude reference point and near-zero values
            if mask.sum() >= 2:
                slope_arr = np.polyfit(
                    np.log(sqrt_h[mask]),
                    np.log(delta_F[mask]),
                    1
                )
                log_slope = float(slope_arr[0])
                print(f"\n  Log-log slope d(log|ΔF|)/d(log sqrt(h)) ≈ {log_slope:.3f}")
                print(f"  (Expected ≈ 1 for O(sqrt(h)) convergence in F)")
            else:
                log_slope = float("nan")
                print("\n  Insufficient non-zero delta_F values for log-log fit.")
                print("  F_discrete is numerically stable across mesh sizes.")
        else:
            log_slope = float("nan")

        # ---------------------------------------- stabilisation check
        F_changes = np.abs(np.diff(F_arr))
        print(f"\nConsecutive |ΔF|: {F_changes}")
        is_stabilising = bool(np.all(F_changes <= F_changes[0] + 1e-8)) if len(F_changes) > 0 else True
        print(f"F_discrete stabilising: {is_stabilising}")

        # ---------------------------------------------------------------- plot
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Exp 3: Mesh Refinement Approximation Rate")

        # Panel 1: F_discrete vs n_intervals
        axes[0].plot(n_intervals_list, F_arr, marker="o", color="steelblue", label="F_discrete")
        axes[0].axhline(F_ref, color="gray", linestyle="--", alpha=0.6,
                        label=f"F_ref (n={n_intervals_list[-1]})")
        axes[0].set_xlabel("Number of intervals n")
        axes[0].set_ylabel("Discrete objective F")
        axes[0].set_title("F_discrete vs Mesh Intervals")
        axes[0].set_xticks(n_intervals_list)
        axes[0].legend()

        # Panel 2: |F(h) - F_ref| vs sqrt(mesh_size)
        non_ref_mask = np.array([n != n_intervals_list[-1] for n in n_intervals_list])
        if non_ref_mask.sum() > 0:
            axes[1].plot(
                sqrt_h[non_ref_mask], delta_F[non_ref_mask],
                marker="s", color="darkorange", label="|F(h) - F_ref|"
            )
            axes[1].scatter(sqrt_h, Delta_arr, color="seagreen", marker="^",
                            zorder=5, label="|J_cont - F_disc| (≈0)")
            if not np.isnan(log_slope):
                # Overlay O(sqrt(h)) reference line
                h_line = sqrt_h[non_ref_mask]
                C = delta_F[non_ref_mask].max() / h_line.max() if h_line.max() > 0 else 1.0
                axes[1].plot(h_line, C * h_line, "--", color="gray",
                             alpha=0.7, label=f"O(√h)  slope≈{log_slope:.2f}")
        else:
            axes[1].text(0.5, 0.5, "Only one mesh size; no gap to plot",
                         transform=axes[1].transAxes, ha="center")
        axes[1].set_xlabel("sqrt(mesh_size) = sqrt(1/n)")
        axes[1].set_ylabel("|F(h) - F_ref|")
        axes[1].set_title("Approximation Gap vs sqrt(mesh_size)")
        axes[1].legend()

        plt.tight_layout()
        plot_path = os.path.join(RESULTS_DIR, "exp_3_mesh.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\nPlot saved to {plot_path}")

        # -------------------------------------------- assemble JSON summary
        for n in n_intervals_list:
            d = run_data[n]
            summary["runs"].append({
                "n_intervals": n,
                "mesh_size": d["mesh_size"],
                "times": d["times"],
                "F_discrete": d["F_discrete"],
                "J_continuous": d["J_continuous"],
                "Delta": d["Delta"],
                "n_iter": d["n_iter"],
                "converged": d["converged"],
                "runtime_s": d["runtime"],
                "nesting_ok": d["nesting_ok"],
                "nesting_margin": d["nesting_margin"],
                "F_history": d["F_history"],
            })
        summary["rate_analysis"] = {
            "F_reference": float(F_ref),
            "n_reference": int(n_intervals_list[-1]),
            "delta_F_from_reference": delta_F.tolist(),
            "Delta_abs": Delta_arr.tolist(),
            "log_log_slope": log_slope,
            "F_stabilising": is_stabilising,
            "consecutive_abs_delta_F": F_changes.tolist(),
        }

    except Exception as exc:
        print(f"\nError during experiment: {exc}")
        traceback.print_exc()
        summary["error"] = str(exc)

    # ------------------------------------------------------------ save JSON
    json_path = os.path.join(RESULTS_DIR, "exp_3_results.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, cls=NumpyEncoder)
    print(f"Results saved to {json_path}")

    # -------------------------------------------------------------- summary
    print("\n=== Summary ===")
    print(f"{'n':>4}  {'h':>6}  {'F_discrete':>12}  {'Delta':>10}  {'runtime':>8}")
    for run in summary.get("runs", []):
        print(f"{run['n_intervals']:>4}  {run['mesh_size']:>6.4f}  "
              f"{run['F_discrete']:>12.6f}  {run['Delta']:>10.4e}  "
              f"{run['runtime_s']:>8.1f}s")
    rate = summary.get("rate_analysis", {})
    if "log_log_slope" in rate and not np.isnan(rate["log_log_slope"]):
        print(f"\nLog-log slope (approx rate): {rate['log_log_slope']:.3f}")
        print("(O(sqrt(h)) corresponds to slope ≈ 1 in log|ΔF| vs log sqrt(h))")
    print(f"F stabilising across refinements: {rate.get('F_stabilising', '?')}")
    if "error" in summary:
        print(f"  ERROR: {summary['error']}")


if __name__ == "__main__":
    main()
