"""
diagnostics.py
==============
Convergence diagnostics and visualisation for the multimarginal
q_x-Bass calibration optimisation.
"""

from typing import Optional

import numpy as np

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; override before pyplot import
import matplotlib.pyplot as plt
import seaborn as sns

import ot


def plot_convergence(
    results: dict,
    title: str = "Convergence",
    save_path: Optional[str] = None,
) -> None:
    """Plot a 3-panel convergence figure.

    Panels: (1) objective F_history, (2) subgradient norms G_norm_history,
    (3) step norms step_norm_history.

    Parameters
    ----------
    results:
        Dict returned by ``outer_solver.solve_outer_optimization``.
    title:
        Figure title.
    save_path:
        File path to save the figure.  Displayed interactively if None.
    """
    F = results.get("F_history", [])
    G = results.get("G_norm_history", [])
    S = results.get("step_norm_history", [])
    iters = range(len(F))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(title)

    axes[0].plot(iters, F, color="steelblue")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Objective F")
    axes[0].set_title("Objective")

    axes[1].semilogy(iters, G, color="darkorange")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("||G||_F")
    axes[1].set_title("Subgradient Norm")

    axes[2].semilogy(iters, S, color="seagreen")
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("||P_new - P||_F")
    axes[2].set_title("Step Norm")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


def plot_multiple_initializations(
    results_list: list,
    title: str = "Multiple Initializations",
    save_path: Optional[str] = None,
) -> None:
    """Plot objective histories from multiple initialisations on the same axes.

    Parameters
    ----------
    results_list:
        List of result dicts (one per initialisation).
    title:
        Figure title.
    save_path:
        Save path for the figure.
    """
    palette = sns.color_palette("tab10", n_colors=len(results_list))
    linestyles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]

    fig, ax = plt.subplots(figsize=(8, 5))
    for idx, res in enumerate(results_list):
        F = res.get("F_history", [])
        ls = linestyles[idx % len(linestyles)]
        seed = res.get("seed", idx)
        ax.plot(
            range(len(F)), F,
            color=palette[idx], linestyle=ls,
            label=f"seed={seed}",
        )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective F")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


def plot_objective_vs_mesh(
    mesh_sizes: np.ndarray,
    objectives: np.ndarray,
    title: str = "Grid Refinement",
    save_path: Optional[str] = None,
) -> None:
    """Plot objective values vs mesh sizes.

    Parameters
    ----------
    mesh_sizes:
        Array of mesh sizes (e.g., m values or h values).
    objectives:
        Objective values corresponding to each mesh size.  May be a 1-D
        array (point estimates) or a 2-D array where axis=1 holds repeated
        runs (error bars are then computed as std across axis=1).
    title:
        Figure title.
    save_path:
        Save path for the figure.
    """
    objectives = np.asarray(objectives)
    fig, ax = plt.subplots(figsize=(7, 5))

    if objectives.ndim == 2:
        means = objectives.mean(axis=1)
        stds = objectives.std(axis=1)
        ax.errorbar(mesh_sizes, means, yerr=stds, marker="o", capsize=4, color="steelblue")
    else:
        ax.plot(mesh_sizes, objectives, marker="o", color="steelblue")

    ax.set_xlabel("Mesh size")
    ax.set_ylabel("Objective")
    ax.set_title(title)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


def plot_marginals(
    X_hat: np.ndarray,
    P: np.ndarray,
    times: np.ndarray,
    title: str = "Marginals",
    save_path: Optional[str] = None,
) -> None:
    """Plot recovered discrete marginals (weighted bar charts) at each time.

    Parameters
    ----------
    X_hat:
        Support grid of shape (n_times, m).
    P:
        Weight matrix of shape (n_times, m).
    times:
        Time grid of shape (n_times,).
    title:
        Figure title.
    save_path:
        Save path for the figure.
    """
    n_times, m = X_hat.shape
    ncols = min(n_times, 4)
    nrows = (n_times + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    fig.suptitle(title)

    palette = sns.color_palette("viridis", n_colors=n_times)
    for i in range(n_times):
        ax = axes[i // ncols][i % ncols]
        ax.bar(X_hat[i], P[i], width=(X_hat[i].max() - X_hat[i].min()) / (m + 1),
               color=palette[i], alpha=0.8)
        ax.set_title(f"t = {times[i]:.3g}")
        ax.set_xlabel("x")
        ax.set_ylabel("weight")

    # Hide unused subplots
    for idx in range(n_times, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


def compute_wasserstein_between_marginals(
    X1: np.ndarray,
    w1: np.ndarray,
    X2: np.ndarray,
    w2: np.ndarray,
) -> float:
    """Compute the Wasserstein-1 distance between two discrete 1D marginals.

    Uses POT: ``ot.emd2(w1, w2, cost_matrix)`` where
    ``cost_matrix[i,j] = |X1[i] - X2[j]|``.

    Parameters
    ----------
    X1:
        Support atoms of the first marginal, shape (n1,).
    w1:
        Probability weights of the first marginal, shape (n1,).
    X2:
        Support atoms of the second marginal, shape (n2,).
    w2:
        Probability weights of the second marginal, shape (n2,).

    Returns
    -------
    float
        Wasserstein-1 distance.
    """
    X1 = np.asarray(X1, dtype=float)
    X2 = np.asarray(X2, dtype=float)
    w1 = np.asarray(w1, dtype=float)
    w2 = np.asarray(w2, dtype=float)
    # Normalise to avoid numerical issues
    w1 = w1 / w1.sum()
    w2 = w2 / w2.sum()
    cost_matrix = np.abs(X1[:, None] - X2[None, :])
    return float(ot.emd2(w1, w2, cost_matrix))


def compute_feasibility_residuals(
    P: np.ndarray,
    X_hat: np.ndarray,
    tol: float = 1e-5,
) -> dict:
    """Compute residuals for feasibility conditions.

    Parameters
    ----------
    P:
        Weight matrix of shape (n_times, m).
    X_hat:
        Support grid (used for API consistency).
    tol:
        Tolerance (unused in computation; returned for reference).

    Returns
    -------
    dict
        Keys: 'max_nonneg_violation', 'max_rowsum_residual', 'row_sums'.
    """
    row_sums = P.sum(axis=1)
    max_nonneg_violation = float(np.maximum(-P, 0).max())
    max_rowsum_residual = float(np.abs(row_sums - 1.0).max())
    return {
        "max_nonneg_violation": max_nonneg_violation,
        "max_rowsum_residual": max_rowsum_residual,
        "row_sums": row_sums,
    }


def summarize_results(
    results: dict,
    X_hat: np.ndarray,
    times: np.ndarray,
) -> dict:
    """Compute summary statistics from optimisation results.

    Parameters
    ----------
    results:
        Dict returned by ``outer_solver.solve_outer_optimization``.
    X_hat:
        Support grid of shape (n_times, m).
    times:
        Time grid of shape (n_times,).

    Returns
    -------
    dict
        Keys: 'final_objective', 'converged', 'n_iter', 'feasibility_residuals'.
    """
    P_opt = results.get("P_optimal", np.zeros((1, 1)))
    feas = compute_feasibility_residuals(P_opt, X_hat)
    return {
        "final_objective": results.get("final_objective", float("nan")),
        "converged": results.get("converged", False),
        "n_iter": results.get("n_iter", 0),
        "feasibility_residuals": feas,
    }
