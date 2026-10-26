"""
one_step_dual.py
================
q_x-Bass one-step weak martingale transport dual  (fully vectorised).

Key mathematical objects
------------------------
psi: function on y_support (size m_nu)
psi*(u) = max_j (u * y_support[j] - psi[j])          -- convex conjugate

C_q transform  (batch, no Python loops over atoms):
  psi^{C_q}(x) = sup_a ( a*x - E_{z~N(x,var)}[psi*(a+z)] )

Dual objective and analytical gradient:
  D(psi; mu, nu) = sum_i mu_w[i] * (psi_cq[i] + 0.5*var)
                 - sum_j nu_w[j] * (psi[j] - y_j^2/2)
  dD/dpsi[k]    = sum_i mu_w[i] * P(argmax_j((a_opt[i]+z)*y_j-psi[j])==k) - nu_w[k]

Weak transport value:
  WT_I^q(mu, nu) = 2 * max_psi D(psi; mu, nu)

Performance notes
-----------------
All inner loops over support atoms and quadrature nodes are replaced by
numpy broadcasting.  Gauss-Hermite nodes are cached via lru_cache.
The analytical gradient eliminates the O(m_nu) extra function evaluations
that finite-difference L-BFGS-B would require.
"""

from functools import lru_cache

import numpy as np
import scipy.optimize as sco


# ---------------------------------------------------------------------------
# Cached quadrature nodes
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def _gauss_hermite(n: int):
    """Return (nodes, weights) for n-point Gauss-Hermite quadrature, cached."""
    return np.polynomial.hermite.hermgauss(n)


# ---------------------------------------------------------------------------
# Scalar / vector conjugate  (kept for backward compatibility and tests)
# ---------------------------------------------------------------------------

def psi_conjugate(
    u: float,
    psi_values: np.ndarray,
    y_support: np.ndarray,
) -> float:
    """Compute psi*(u) = max_j (u * y_support[j] - psi_values[j]).

    Parameters
    ----------
    u:
        Evaluation point.
    psi_values:
        Function values at y_support, shape (m_nu,).
    y_support:
        Target support points, shape (m_nu,).

    Returns
    -------
    float
    """
    return float(np.max(u * y_support - psi_values))


def psi_conjugate_vec(
    u_vec: np.ndarray,
    psi_values: np.ndarray,
    y_support: np.ndarray,
) -> np.ndarray:
    """Vectorised psi*(u) over u_vec.

    Parameters
    ----------
    u_vec:
        Evaluation points, shape (n,).
    psi_values:
        Function values at y_support, shape (m_nu,).
    y_support:
        Target support points, shape (m_nu,).

    Returns
    -------
    np.ndarray of shape (n,).
    """
    return np.max(
        u_vec[:, None] * y_support[None, :] - psi_values[None, :], axis=1
    )


def expect_psi_conjugate(
    a: float,
    x: float,
    kernel_var: float,
    psi_values: np.ndarray,
    y_support: np.ndarray,
    n_quad: int = 32,
) -> float:
    """Compute E_{z~N(x, kernel_var)}[psi*(a+z)] via Gauss-Hermite quadrature.

    Scalar interface kept for API compatibility.

    Parameters
    ----------
    a:
        Shift parameter.
    x:
        Kernel centre.
    kernel_var:
        Kernel variance sigma0^2*(t-s).
    psi_values:
        Values of psi at y_support.
    y_support:
        Target support atoms.
    n_quad:
        Number of quadrature nodes.

    Returns
    -------
    float
    """
    nodes, weights = _gauss_hermite(n_quad)
    # z = x + sqrt(2*var)*node  =>  a+z = (a+x) + sqrt(2*var)*node
    u_pts = (a + x) + np.sqrt(2.0 * kernel_var) * nodes
    psi_star_vals = psi_conjugate_vec(u_pts, psi_values, y_support)
    return float(np.dot(weights, psi_star_vals) / np.sqrt(np.pi))


# ---------------------------------------------------------------------------
# Vectorised batch C_q transform  (core hot path)
# ---------------------------------------------------------------------------

def _cq_transform_batch(
    x_support: np.ndarray,
    kernel_var: float,
    psi_values: np.ndarray,
    y_support: np.ndarray,
    n_quad: int = 32,
    n_grid: int = 80,
) -> tuple:
    """Fully vectorised C_q-transform over all x simultaneously.

    Uses numpy broadcasting: no Python loops over source atoms, a-grid
    points, or quadrature nodes.

    Shape algebra
    -------------
    u[i, k, q] = a_grid[k] + x_support[i] + sqrt(2*var)*nodes[q]  (m_mu, n_grid, n_quad)
    psi_star[i, k, q] = max_j ( u[i,k,q]*y[j] - psi[j] )         (m_mu, n_grid, n_quad)
    E_psi_star[i, k]  = dot(weights, psi_star[i,k,:]) / sqrt(pi)  (m_mu, n_grid)
    obj[i, k]         = a_grid[k]*x[i] - E_psi_star[i,k]          (m_mu, n_grid)
    cq_vals[i]        = max_k obj[i, k]                            (m_mu,)

    Parameters
    ----------
    x_support: (m_mu,)
    kernel_var: scalar
    psi_values: (m_nu,)
    y_support:  (m_nu,)
    n_quad: quadrature nodes
    n_grid: discrete a-grid resolution

    Returns
    -------
    (cq_values, a_optimal) : each shape (m_mu,)
    """
    nodes, weights = _gauss_hermite(n_quad)
    std = np.sqrt(kernel_var)

    # a-grid spanning the relevant range for all x
    a_lo = float(y_support.min() - x_support.max() - 3.0 * std)
    a_hi = float(y_support.max() - x_support.min() + 3.0 * std)
    if a_hi <= a_lo:
        a_hi = a_lo + 1.0
    a_grid = np.linspace(a_lo, a_hi, n_grid)  # (n_grid,)

    # Quadrature evaluation points: (m_mu, n_grid, n_quad)
    u = (a_grid[None, :, None]
         + x_support[:, None, None]
         + np.sqrt(2.0 * kernel_var) * nodes[None, None, :])

    # psi_star: max over m_nu — shape (m_mu, n_grid, n_quad)
    # Intermediate (m_mu, n_grid, n_quad, m_nu) is formed then reduced immediately.
    psi_star = np.max(
        u[:, :, :, None] * y_support[None, None, None, :]
        - psi_values[None, None, None, :],
        axis=-1,
    )

    # E[psi*(a+z)] for each (x_i, a_k): (m_mu, n_grid)
    E_psi_star = (psi_star @ weights) / np.sqrt(np.pi)

    # Objective: a*x - E[psi*(a+z)]: (m_mu, n_grid)
    obj = a_grid[None, :] * x_support[:, None] - E_psi_star

    best_k = np.argmax(obj, axis=1)          # (m_mu,)
    idx = np.arange(len(x_support))
    cq_vals = obj[idx, best_k]
    a_opts = a_grid[best_k]

    return cq_vals, a_opts


# ---------------------------------------------------------------------------
# Public C_q transform functions  (delegate to batch)
# ---------------------------------------------------------------------------

def cq_transform_at_x(
    x: float,
    kernel_var: float,
    psi_values: np.ndarray,
    y_support: np.ndarray,
    n_quad: int = 32,
    n_grid: int = 80,
) -> tuple:
    """Compute psi^{C_q}(x) = sup_a (a*x - E_{z~N(x,var)}[psi*(a+z)]).

    Delegates to the fully vectorised batch implementation.

    Parameters
    ----------
    x: scalar source atom.
    kernel_var: kernel variance.
    psi_values: shape (m_nu,).
    y_support: shape (m_nu,).
    n_quad: quadrature nodes.
    n_grid: a-grid resolution (replaces old coarse-then-refine approach).

    Returns
    -------
    (cq_value, a_optimal) : tuple[float, float]
    """
    cq_vals, a_opts = _cq_transform_batch(
        np.asarray([x], dtype=float), kernel_var,
        psi_values, y_support, n_quad, n_grid,
    )
    return float(cq_vals[0]), float(a_opts[0])


def cq_transform(
    x_support: np.ndarray,
    kernel_var: float,
    psi_values: np.ndarray,
    y_support: np.ndarray,
    n_quad: int = 32,
) -> tuple:
    """Vectorised C_q-transform over all x in x_support.

    Parameters
    ----------
    x_support: (m_mu,)
    kernel_var: scalar
    psi_values: (m_nu,)
    y_support: (m_nu,)
    n_quad: quadrature nodes

    Returns
    -------
    (cq_values, a_optimal) : each shape (m_mu,)
    """
    return _cq_transform_batch(x_support, kernel_var, psi_values, y_support, n_quad)


# ---------------------------------------------------------------------------
# Dual objective and analytical gradient
# ---------------------------------------------------------------------------

def _dual_value_and_grad(
    psi_values: np.ndarray,
    x_support: np.ndarray,
    mu_weights: np.ndarray,
    y_support: np.ndarray,
    nu_weights: np.ndarray,
    kernel_var: float,
    n_quad: int = 32,
) -> tuple:
    """Compute D(psi) and its gradient dD/dpsi simultaneously.

    dD/dpsi[k] = sum_i mu_w[i] * P(argmax_j((a_opt[i]+z)*y_j - psi[j]) == k)
               - nu_w[k]

    where z ~ N(x_i, kernel_var) and a_opt[i] is the discrete maximiser
    of the C_q transform at x_i.

    Parameters
    ----------
    psi_values: (m_nu,)
    x_support: (m_mu,)
    mu_weights: (m_mu,)
    y_support: (m_nu,)
    nu_weights: (m_nu,)
    kernel_var: scalar
    n_quad: quadrature nodes

    Returns
    -------
    (D, grad_D) : float, np.ndarray of shape (m_nu,)
    """
    nodes, weights = _gauss_hermite(n_quad)
    m_nu = len(psi_values)

    # Batch C_q transform
    cq_vals, a_opts = _cq_transform_batch(
        x_support, kernel_var, psi_values, y_support, n_quad
    )

    # Dual value
    term_mu = float(np.dot(mu_weights, cq_vals + 0.5 * kernel_var))
    term_nu = float(np.dot(nu_weights, psi_values - 0.5 * y_support ** 2))
    D = term_mu - term_nu

    # Analytical gradient: quadrature points at optimal a_opt
    # u_pts[i, q] = a_opt[i] + x[i] + sqrt(2*kv)*nodes[q]  (m_mu, n_quad)
    u_pts = (a_opts[:, None] + x_support[:, None]
             + np.sqrt(2.0 * kernel_var) * nodes[None, :])

    # Which atom wins at each quadrature point: argmax_j (u*y[j] - psi[j])
    # scores: (m_mu, n_quad, m_nu)
    scores = (u_pts[:, :, None] * y_support[None, None, :]
              - psi_values[None, None, :])
    argmax_k = np.argmax(scores, axis=-1)          # (m_mu, n_quad)

    # Contribution: mu_w[i] * weights[q] / sqrt(pi)
    w_mat = mu_weights[:, None] * (weights[None, :] / np.sqrt(np.pi))  # (m_mu, n_quad)

    grad_D = np.zeros(m_nu)
    np.add.at(grad_D, argmax_k.ravel(), w_mat.ravel())
    grad_D -= nu_weights  # dD/dpsi[k] = (sum term) - nu_w[k]

    return D, grad_D


def dual_objective(
    psi_values: np.ndarray,
    x_support: np.ndarray,
    mu_weights: np.ndarray,
    y_support: np.ndarray,
    nu_weights: np.ndarray,
    kernel_var: float,
    n_quad: int = 32,
) -> float:
    """Compute D(psi; mu, nu).

    D(psi) = sum_i mu_w[i] * (psi_cq[i] + 0.5*kernel_var)
           - sum_j nu_w[j] * (psi[j] - y_j^2/2)

    Parameters
    ----------
    psi_values: (m_nu,)
    x_support: (m_mu,)
    mu_weights: (m_mu,)
    y_support: (m_nu,)
    nu_weights: (m_nu,)
    kernel_var: scalar
    n_quad: quadrature nodes

    Returns
    -------
    float
    """
    D, _ = _dual_value_and_grad(
        psi_values, x_support, mu_weights, y_support, nu_weights, kernel_var, n_quad
    )
    return D


# ---------------------------------------------------------------------------
# One-step dual optimisation
# ---------------------------------------------------------------------------

def optimize_dual_1d(
    x_support: np.ndarray,
    mu_weights: np.ndarray,
    y_support: np.ndarray,
    nu_weights: np.ndarray,
    kernel_var: float,
    n_iter: int = 50,
    n_quad: int = 32,
) -> dict:
    """Solve the one-step dual max_psi D(psi) via L-BFGS-B with analytical gradient.

    D is concave in psi so -D is convex; L-BFGS-B finds the global minimum.
    Using the analytical gradient eliminates the O(m_nu) extra function
    evaluations required by finite-difference L-BFGS-B.

    Parameters
    ----------
    x_support: (m_mu,) source atoms.
    mu_weights: (m_mu,) source weights.
    y_support: (m_nu,) target atoms.
    nu_weights: (m_nu,) target weights.
    kernel_var: kernel variance sigma0^2 * h_i.
    n_iter: maximum L-BFGS-B outer iterations.
    n_quad: Gauss-Hermite quadrature nodes.

    Returns
    -------
    dict with keys: 'psi_optimal', 'a_optimal', 'dual_value', 'wt_value',
                    'n_iter', 'converged', 'x_support', 'y_support', 'nu_weights'.
    """
    # Initialise at psi(y) = 0.5*y^2  (identity-transport potential)
    psi0 = 0.5 * y_support ** 2

    def neg_dual_and_grad(psi_flat: np.ndarray):
        # Returns (-D, -grad_D) for minimisation of -D
        D, grad_D = _dual_value_and_grad(
            psi_flat, x_support, mu_weights, y_support, nu_weights, kernel_var, n_quad
        )
        return -D, -grad_D

    result = sco.minimize(
        neg_dual_and_grad,
        psi0,
        method="L-BFGS-B",
        jac=True,          # function returns (fun, jac) together
        options={"maxiter": n_iter, "ftol": 1e-10, "gtol": 1e-6},
    )

    psi_opt = result.x
    dual_val = -result.fun
    cq_vals, a_opt = _cq_transform_batch(
        x_support, kernel_var, psi_opt, y_support, n_quad
    )

    return {
        "psi_optimal": psi_opt,
        "a_optimal": a_opt,
        "dual_value": float(dual_val),
        "wt_value": float(2.0 * dual_val),
        "n_iter": result.nit,
        "converged": result.success,
        # Extra fields used by simulate_bass_path and diagnostics
        "x_support": x_support,
        "y_support": y_support,
        "nu_weights": nu_weights,
    }


def compute_wt_value(
    x_support: np.ndarray,
    mu_weights: np.ndarray,
    y_support: np.ndarray,
    nu_weights: np.ndarray,
    kernel_var: float,
    n_quad: int = 32,
) -> float:
    """Compute WT_I^q(mu, nu) = 2 * max_psi D(psi; mu, nu).

    Parameters
    ----------
    x_support: (m_mu,)
    mu_weights: (m_mu,)
    y_support: (m_nu,)
    nu_weights: (m_nu,)
    kernel_var: scalar
    n_quad: quadrature nodes

    Returns
    -------
    float
    """
    sol = optimize_dual_1d(
        x_support, mu_weights, y_support, nu_weights, kernel_var, n_quad=n_quad
    )
    return sol["wt_value"]


# ---------------------------------------------------------------------------
# Outer subgradient  (fully vectorised over atoms and quadrature nodes)
# ---------------------------------------------------------------------------

def compute_outer_subgradient(
    x_support_list: list,
    y_support_list: list,
    P: np.ndarray,
    kernel_vars: np.ndarray,
    dual_solutions: list,
    n_quad: int = 32,
) -> np.ndarray:
    """Compute the outer subgradient G of F_tilde(P) w.r.t. P.

    F_tilde(P) = sum_i WT_I^{q^(i)}(eta_i(P), eta_{i+1}(P))

    For each time i and atom j:
      Source contribution (interval i):
        G[i, j] += 2 * (psi_cq_{i,j} + 0.5*kvar_i)
        where psi_cq_{i,j} = a_opt_i[j]*x[j] - E[psi_i*(a_opt_i[j]+z)]

      Target contribution (interval i, atoms in y_support):
        G[i+1, k] -= 2 * (psi_opt_i[k] - y[k]^2 / 2)

    All atom loops are vectorised using numpy broadcasting.

    Parameters
    ----------
    x_support_list: list of (m_mu,) arrays, one per time step.
    y_support_list: list of (m_nu,) arrays, one per interval.
    P: weight matrix (n_times, m).
    kernel_vars: (n_intervals,).
    dual_solutions: list of dicts from optimize_dual_1d.
    n_quad: quadrature nodes.

    Returns
    -------
    np.ndarray of shape (n_times, m).
    """
    nodes, weights = _gauss_hermite(n_quad)
    n_times, m = P.shape
    n_intervals = n_times - 1
    G = np.zeros((n_times, m))

    for i in range(n_intervals):
        x_sup = x_support_list[i]    # (m_mu,)
        y_sup = y_support_list[i]    # (m_nu,)
        kvar = kernel_vars[i]
        sol = dual_solutions[i]
        psi_opt = sol["psi_optimal"]  # (m_nu,)
        a_opt = sol["a_optimal"]      # (m_mu,)

        # Source contribution: vectorised over j
        # u_pts[j, q] = a_opt[j] + x_sup[j] + sqrt(2*kv)*nodes[q]  (m_mu, n_quad)
        u_pts = (a_opt[:, None] + x_sup[:, None]
                 + np.sqrt(2.0 * kvar) * nodes[None, :])
        # psi_star[j, q] = max_k (u_pts[j,q]*y[k] - psi[k])        (m_mu, n_quad)
        psi_star = np.max(
            u_pts[:, :, None] * y_sup[None, None, :]
            - psi_opt[None, None, :],
            axis=-1,
        )
        E_psi_star = (psi_star @ weights) / np.sqrt(np.pi)  # (m_mu,)
        psi_cq = a_opt * x_sup - E_psi_star                  # (m_mu,)
        G[i] += 2.0 * (psi_cq + 0.5 * kvar)

        # Target contribution: vectorised over k
        G[i + 1] += -2.0 * (psi_opt - 0.5 * y_sup ** 2)

    return G
