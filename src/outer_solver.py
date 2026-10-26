"""
outer_solver.py
===============
Projected subgradient outer optimisation algorithm for the multimarginal
q_x-Bass calibration problem.

Implements Algorithm 3 / Theorem 4.8 from the paper.  The outer loop
minimises F_tilde(P) = sum_i WT_I^{q^(i)}(eta_i(P), eta_{i+1}(P)) over the
feasible set K^epsilon via projected subgradient steps.
"""

from typing import Optional

import numpy as np

try:
    from joblib import Parallel, delayed
    _JOBLIB_AVAILABLE = True
except ImportError:
    _JOBLIB_AVAILABLE = False

from src import constraints, one_step_dual, reference_model


def step_size_schedule(
    k: int,
    schedule: str = "harmonic",
    tau0: float = 1.0,
) -> float:
    """Compute the step size tau_k for subgradient iteration k (0-indexed).

    Parameters
    ----------
    k:
        Iteration index (0-indexed).
    schedule:
        'harmonic'  – tau0 / (k + 1)  (sum infty, square-summable)
        'sqrt'      – tau0 / sqrt(k + 1)  (same conditions)
    tau0:
        Initial step size multiplier.

    Returns
    -------
    float
    """
    if schedule == "harmonic":
        return tau0 / (k + 1)
    elif schedule == "sqrt":
        return tau0 / np.sqrt(k + 1)
    else:
        raise ValueError(f"Unknown schedule '{schedule}'. Choose 'harmonic' or 'sqrt'.")


def projected_subgradient_step(
    P: np.ndarray,
    G: np.ndarray,
    tau: float,
    X_hat: np.ndarray,
    epsilon: float,
    payoff_constraints: Optional[list] = None,
) -> np.ndarray:
    """Perform one projected subgradient step.

    P_new = Pi_{K^epsilon}(P - tau * G)

    Parameters
    ----------
    P:
        Current weight matrix of shape (n_times, m).
    G:
        Subgradient matrix of same shape.
    tau:
        Step size.
    X_hat:
        Support grid of shape (n_times, m).
    epsilon:
        Interior buffer for the feasible set.
    payoff_constraints:
        Optional list of (i, phi_values, c) payoff constraints.

    Returns
    -------
    np.ndarray
        Updated weight matrix of shape (n_times, m).
    """
    P_step = P - tau * G
    return constraints.project_onto_feasible(P_step, X_hat, epsilon, payoff_constraints)


def solve_outer_optimization(
    X_hat: np.ndarray,
    sigma0: float,
    times: np.ndarray,
    P_init: np.ndarray,
    epsilon: float = 1e-6,
    payoff_constraints: Optional[list] = None,
    max_iter: int = 100,
    tol: float = 1e-5,
    schedule: str = "harmonic",
    tau0: float = 0.5,
    n_quad: int = 32,
    verbose: bool = False,
    parallel: bool = False,
    n_workers: int = 4,
) -> dict:
    """Run the projected subgradient outer optimisation loop.

    Parameters
    ----------
    X_hat:
        Support grid of shape (n_times, m).
    sigma0:
        Constant volatility of the reference diffusion.
    times:
        Monotone increasing time grid of shape (n_times,).
    P_init:
        Initial feasible weight matrix of shape (n_times, m).
    epsilon:
        Interior buffer for K^epsilon.
    payoff_constraints:
        Optional list of (i, phi_values, c) tuples.
    max_iter:
        Maximum number of outer iterations.
    tol:
        Convergence tolerance on the step norm ||P_new - P||_F.
    schedule:
        Step-size schedule: 'harmonic' or 'sqrt'.
    tau0:
        Initial step-size multiplier.
    n_quad:
        Gauss-Hermite quadrature nodes for the dual.
    verbose:
        Print progress if True.
    parallel:
        Use joblib for parallel dual solves if True.
    n_workers:
        Number of parallel workers (used only if parallel=True).

    Returns
    -------
    dict
        Keys: 'P_optimal', 'F_history', 'G_norm_history', 'step_norm_history',
              'dual_solutions_final', 'n_iter', 'converged', 'final_objective'.
    """
    n_times, m = X_hat.shape
    n_intervals = n_times - 1

    # Pre-compute kernel variances for each interval
    kernel_vars = np.array(
        [reference_model.kernel_variance(times[i], times[i + 1], sigma0)
         for i in range(n_intervals)]
    )

    P = P_init.copy()
    F_history = []
    G_norm_history = []
    step_norm_history = []
    P_history = {}
    converged = False

    def _solve_interval(i: int) -> dict:
        return one_step_dual.optimize_dual_1d(
            x_support=X_hat[i],
            mu_weights=P[i],
            y_support=X_hat[i + 1],
            nu_weights=P[i + 1],
            kernel_var=kernel_vars[i],
            n_quad=n_quad,
        )

    for k in range(max_iter):
        # --- Step a: solve one-step dual for each interval ---
        if parallel and _JOBLIB_AVAILABLE:
            dual_solutions = Parallel(n_jobs=n_workers)(
                delayed(_solve_interval)(i) for i in range(n_intervals)
            )
        else:
            dual_solutions = [_solve_interval(i) for i in range(n_intervals)]

        # --- Step b: total objective ---
        F = sum(sol["wt_value"] for sol in dual_solutions)
        F_history.append(F)

        # --- Step c: outer subgradient ---
        G = one_step_dual.compute_outer_subgradient(
            x_support_list=[X_hat[i] for i in range(n_times)],
            y_support_list=[X_hat[i + 1] for i in range(n_intervals)],
            P=P,
            kernel_vars=kernel_vars,
            dual_solutions=dual_solutions,
            n_quad=n_quad,
        )
        G_norm = float(np.linalg.norm(G, "fro"))
        G_norm_history.append(G_norm)

        # --- Step d: step size ---
        tau_k = step_size_schedule(k, schedule, tau0)

        # --- Step e: projected step ---
        P_new = projected_subgradient_step(P, G, tau_k, X_hat, epsilon, payoff_constraints)

        # --- Step f: step norm ---
        step_norm = float(np.linalg.norm(P_new - P, "fro"))
        step_norm_history.append(step_norm)

        # --- Step g: record ---
        if k % 10 == 0:
            P_history[k] = P_new.copy()

        if verbose:
            print(
                f"Iter {k:4d} | F = {F:.6f} | |G|_F = {G_norm:.4e} "
                f"| step = {step_norm:.4e} | tau = {tau_k:.4e}"
            )

        # --- Step h: update ---
        P = P_new

        # --- Step i: convergence check ---
        if step_norm < tol:
            converged = True
            if verbose:
                print(f"Converged at iteration {k}.")
            break

    return {
        "P_optimal": P,
        "F_history": F_history,
        "G_norm_history": G_norm_history,
        "step_norm_history": step_norm_history,
        "P_history": P_history,
        "dual_solutions_final": dual_solutions,
        "n_iter": k + 1,
        "converged": converged,
        "final_objective": F_history[-1] if F_history else float("nan"),
    }


def run_from_multiple_initializations(
    X_hat: np.ndarray,
    sigma0: float,
    times: np.ndarray,
    n_inits: int = 2,
    epsilon: float = 1e-6,
    payoff_constraints: Optional[list] = None,
    max_iter: int = 100,
    tol: float = 1e-5,
    schedule: str = "harmonic",
    tau0: float = 0.5,
    seeds: Optional[list] = None,
) -> list:
    """Run the outer optimisation from multiple feasible initialisations.

    Parameters
    ----------
    X_hat:
        Support grid of shape (n_times, m).
    sigma0:
        Constant volatility.
    times:
        Monotone increasing time grid of shape (n_times,).
    n_inits:
        Number of initialisations.
    epsilon:
        Interior buffer.
    payoff_constraints:
        Optional payoff constraint list.
    max_iter:
        Maximum outer iterations per run.
    tol:
        Convergence tolerance.
    schedule:
        Step-size schedule.
    tau0:
        Initial step-size multiplier.
    seeds:
        Random seeds for each initialisation.  Defaults to [0, 1, ..., n_inits-1].

    Returns
    -------
    list
        List of result dicts, one per initialisation.
    """
    if seeds is None:
        seeds = list(range(n_inits))

    results = []
    for seed in seeds:
        P_init = constraints.initialize_feasible_point(X_hat, epsilon=epsilon, seed=seed)
        res = solve_outer_optimization(
            X_hat=X_hat,
            sigma0=sigma0,
            times=times,
            P_init=P_init,
            epsilon=epsilon,
            payoff_constraints=payoff_constraints,
            max_iter=max_iter,
            tol=tol,
            schedule=schedule,
            tau0=tau0,
        )
        res["seed"] = seed
        results.append(res)

    return results
