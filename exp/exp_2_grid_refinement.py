"""
exp_2_grid_refinement.py
========================
Experiment 2: Grid refinement stability.

For increasing support sizes m, runs the outer optimisation and checks that
the objective and recovered marginals stabilise as m grows.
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

from src import constraints, diagnostics, outer_solver, supports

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
    times = np.array([0.0, 0.5, 1.0])   # 2 intervals
    n_times = len(times)
    m_list = [6, 10, 16]
    epsilon = 1e-5
    max_iter = 15
    tau0 = 0.3
    n_quad = 16

    print("=== Experiment 2: Grid Refinement Stability ===")
    print(f"sigma0={sigma0}  times={times}  m_list={m_list}")
    print(f"epsilon={epsilon}  max_iter={max_iter}  tau0={tau0}")

    summary = {
        "sigma0": sigma0, "times": times.tolist(), "m_list": m_list,
        "epsilon": epsilon, "max_iter": max_iter, "tau0": tau0,
        "runs": [],
    }

    run_data = {}   # keyed by m

    try:
        # ------------------------------------------------ solve for each m
        for m in m_list:
            print(f"\n--- m = {m} ---")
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
            F_final = result["final_objective"]
            n_iter = result["n_iter"]
            converged = result["converged"]

            feas = diagnostics.compute_feasibility_residuals(P_opt, X_hat)

            print(f"  F={F_final:.6f}  iter={n_iter}  "
                  f"converged={converged}  time={runtime:.1f}s")
            print(f"  nonneg viol={feas['max_nonneg_violation']:.2e}  "
                  f"rowsum resid={feas['max_rowsum_residual']:.2e}")

            run_data[m] = {
                "X_hat": X_hat,
                "P_opt": P_opt,
                "F": F_final,
                "n_iter": n_iter,
                "converged": converged,
                "runtime": runtime,
                "F_history": result["F_history"],
                "nesting_ok": nesting_ok,
                "nesting_margin": float(nesting_margin),
                "feasibility": {
                    "max_nonneg_violation": feas["max_nonneg_violation"],
                    "max_rowsum_residual": feas["max_rowsum_residual"],
                },
                "marginals": [
                    {"t": float(times[i]),
                     "x": X_hat[i].tolist(),
                     "w": P_opt[i].tolist()}
                    for i in range(n_times)
                ],
            }

        # -------------------------------- Wasserstein between successive refinements
        # Pairs: (8 vs 16) and (16 vs 32)
        wass_pairs = []
        m_pairs = [(m_list[i], m_list[i + 1]) for i in range(len(m_list) - 1)]
        for (m_lo, m_hi) in m_pairs:
            d_lo = run_data[m_lo]
            d_hi = run_data[m_hi]
            w1_per_time = []
            for i in range(n_times):
                w1 = diagnostics.compute_wasserstein_between_marginals(
                    d_lo["X_hat"][i], d_lo["P_opt"][i],
                    d_hi["X_hat"][i], d_hi["P_opt"][i],
                )
                w1_per_time.append(float(w1))
            avg_w1 = float(np.mean(w1_per_time))
            wass_pairs.append({
                "m_from": m_lo, "m_to": m_hi,
                "W1_per_time": w1_per_time,
                "W1_avg": avg_w1,
            })
            print(f"\nW1 between m={m_lo} and m={m_hi}:")
            for i, w in enumerate(w1_per_time):
                print(f"  t={times[i]:.2f}  W1={w:.6e}")
            print(f"  avg W1 = {avg_w1:.6e}")

        # --------------------------------------------------------- print table
        print("\n{:<6}  {:>12}  {:>10}  {:>8}  {:>8}".format(
            "m", "F", "delta_F", "n_iter", "time(s)"
        ))
        prev_F = None
        for m in m_list:
            F = run_data[m]["F"]
            delta_F = abs(F - prev_F) if prev_F is not None else float("nan")
            print("{:<6}  {:>12.6f}  {:>10.6f}  {:>8d}  {:>8.1f}".format(
                m, F, delta_F, run_data[m]["n_iter"], run_data[m]["runtime"]
            ))
            prev_F = F

        # ---------------------------------------------------------------- plot
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Exp 2: Grid Refinement Stability")

        # Panel 1: objective vs m
        F_vals = [run_data[m]["F"] for m in m_list]
        axes[0].plot(m_list, F_vals, marker="o", color="steelblue")
        axes[0].set_xlabel("Support size m")
        axes[0].set_ylabel("Final objective F")
        axes[0].set_title("Objective vs Support Size")
        axes[0].set_xticks(m_list)

        # Panel 2: Wasserstein distances between refinements per time point
        pair_labels = [f"m={p['m_from']}→{p['m_to']}" for p in wass_pairs]
        colors = ["darkorange", "seagreen", "purple"]
        for i_t in range(n_times):
            w1_vals = [p["W1_per_time"][i_t] for p in wass_pairs]
            axes[1].plot(
                pair_labels, w1_vals,
                marker="s", label=f"t={times[i_t]:.2f}", color=colors[i_t]
            )
        axes[1].set_xlabel("Refinement pair")
        axes[1].set_ylabel("W1 distance")
        axes[1].set_title("Wasserstein Distance Between Successive Refinements")
        axes[1].legend()

        plt.tight_layout()
        plot_path = os.path.join(RESULTS_DIR, "exp_2_refinement.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\nPlot saved to {plot_path}")

        # -------------------------------------------- assemble JSON summary
        for m in m_list:
            d = run_data[m]
            summary["runs"].append({
                "m": m,
                "F": d["F"],
                "n_iter": d["n_iter"],
                "converged": d["converged"],
                "runtime_s": d["runtime"],
                "nesting_ok": d["nesting_ok"],
                "nesting_margin": d["nesting_margin"],
                "feasibility": d["feasibility"],
                "marginals": d["marginals"],
                "F_history": d["F_history"],
            })
        summary["wasserstein_pairs"] = wass_pairs

    except Exception as exc:
        print(f"\nError during experiment: {exc}")
        traceback.print_exc()
        summary["error"] = str(exc)

    # ------------------------------------------------------------ save JSON
    json_path = os.path.join(RESULTS_DIR, "exp_2_results.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, cls=NumpyEncoder)
    print(f"Results saved to {json_path}")

    # -------------------------------------------------------------- summary
    print("\n=== Summary ===")
    print(f"{'m':<6}  {'F':>12}  {'delta_F':>10}  {'runtime':>8}")
    prev_F = None
    for run in summary.get("runs", []):
        m = run["m"]
        F = run["F"]
        delta_F = abs(F - prev_F) if prev_F is not None else float("nan")
        print(f"{m:<6}  {F:>12.6f}  {delta_F:>10.6f}  {run['runtime_s']:>8.1f}s")
        prev_F = F
    for pair in summary.get("wasserstein_pairs", []):
        print(f"  W1 m={pair['m_from']}→{pair['m_to']}  avg={pair['W1_avg']:.4e}  "
              f"per_time={[f'{v:.4e}' for v in pair['W1_per_time']]}")
    if "error" in summary:
        print(f"  ERROR: {summary['error']}")


if __name__ == "__main__":
    main()
