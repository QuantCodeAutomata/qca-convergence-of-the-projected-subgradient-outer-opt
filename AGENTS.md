# AGENTS.md — Multimarginal q_x-Bass Calibration Repository

## Project Purpose
Implements the multimarginal q_x-Bass martingale transport calibration problem
in 1D.  The reference diffusion is dM_hat_t = sigma0 * dB_t (constant vol).

## Directory Layout
```
src/                 Core Python source modules
data/                Input data (marginal observations, etc.)
exp/                 Experiment scripts
results/             Output artefacts (figures, CSVs)
tests/               Unit and integration tests
```

## Core Modules (src/)

| Module | Role |
|---|---|
| `reference_model.py` | Gaussian transition kernel q_x^{s,t} = N(x, sigma0^2*(t-s)) |
| `supports.py` | Build nested support grids X_hat of shape (n_times, m) |
| `constraints.py` | Feasible set K^eps: nonnegativity, row sums, martingale coupling; projection via cvxpy |
| `one_step_dual.py` | One-step weak transport dual; psi conjugate; C_q transform; outer subgradient |
| `outer_solver.py` | Projected subgradient outer loop; multiple initializations |
| `bass_interpolation.py` | Continuous-time cost aggregation; Bass path simulation |
| `diagnostics.py` | Convergence plots; Wasserstein distance (POT); feasibility residuals |

## Key Mathematical Objects
- `P` — weight matrix of shape `(n_times, m)`, rows = probability vectors over support atoms
- `X_hat` — support grid shape `(n_times, m)`, must satisfy strict nesting
- `kernel_var = sigma0^2 * (t - s)` — variance of the Gaussian transition kernel
- `psi` — dual variable vector at y_support (size m_nu)
- `psi*(u) = max_j(u*y_j - psi_j)` — convex conjugate of psi
- `psi^{C_q}(x) = sup_a(a*x - E_{z~N(x,var)}[psi*(a+z)])` — C_q transform
- `D(psi) = sum_i mu_w[i]*(psi_cq[i]+0.5*var) - sum_j nu_w[j]*(psi_j - y_j^2/2)`
- `WT_I^q(mu,nu) = 2 * max_psi D(psi)` — weak transport value

## Dependencies
- numpy, scipy — numerics / quadrature / optimisation
- cvxpy (with CLARABEL or SCS solver) — projection onto K^eps
- pot (POT library) — Wasserstein distance computation
- joblib — optional parallel dual solves
- matplotlib, seaborn — diagnostics plots

## Import Pattern
All modules live under `src/` and import each other as:
```python
from src import reference_model, supports, constraints, one_step_dual, outer_solver
```
`outer_solver.py` imports `src.constraints`, `src.one_step_dual`, `src.reference_model`.

## Nesting Condition
`X_hat[i, j] ∈ (min X_hat[i+1,:], max X_hat[i+1,:])` for all i < n_times-1.
Use `supports.check_nesting_condition(X_hat)` to verify.
Use `supports.compute_nesting_margin(X_hat)` to get the minimum margin (> 0 = OK).

## Typical Workflow
1. Build `X_hat` via `supports.build_uniform_support` or `build_quantile_support`
2. Initialise `P` via `constraints.initialize_feasible_point`
3. Run `outer_solver.solve_outer_optimization` (or `run_from_multiple_initializations`)
4. Inspect via `diagnostics.plot_convergence`, `summarize_results`
5. Estimate continuous cost via `bass_interpolation.estimate_continuous_cost`

## Experiment Scripts (exp/)

| Script | Purpose | Key parameters |
|---|---|---|
| `exp_1_convergence.py` | Projected subgradient convergence from 2 inits + serial vs parallel | sigma0=0.3, n_intervals=3, m=10, max_iter=80 |
| `exp_2_grid_refinement.py` | Support-size (m) refinement stability; W1 between successive grids | times=[0,.5,1], m_list=[8,16,32], max_iter=60 |
| `exp_3_mesh_refinement.py` | Temporal mesh refinement; O(√h) approximation rate | m=15, n_intervals_list=[2,4,8], max_iter=60 |
| `exp_4_partial_calibration.py` | Call-price payoff constraints; constrained vs unconstrained solve | m=12, times=[0,.5,1] |

### Shared conventions in exp scripts
- `sys.path.insert(0, <project_root>)` at top so `from src import ...` works from any cwd
- `RESULTS_DIR` constant pointing to `<project_root>/results/`
- `NumpyEncoder(json.JSONEncoder)` for serialising numpy arrays/scalars to JSON
- `os.makedirs(RESULTS_DIR, exist_ok=True)` inside `main()` before any I/O
- Full `try/except` block around solver calls; partial results always written to JSON
- `if __name__ == "__main__": main()` guard at module bottom

### Result dict keys from `solve_outer_optimization`
- `P_optimal` — ndarray (n_times, m)
- `final_objective` — float
- `F_history`, `G_norm_history`, `step_norm_history` — list[float]
- `P_history` — dict {int: ndarray}
- `dual_solutions_final` — list[dict] with keys `wt_value`, `dual_value`, `psi_optimal`, `a_optimal`, `n_iter`, `converged`
- `n_iter`, `converged` — int, bool

### Notes on Exp 3 (mesh refinement)
- `bass_interpolation.estimate_continuous_cost` sums `wt_value` from `dual_solutions_final`, so `J_continuous == F_discrete` by construction → `Delta ≈ 0`
- Meaningful convergence test: compare `|F(h) - F(h_finest)|` across mesh sizes and fit log-log slope vs `sqrt(h)`

## Quadrature
Gauss-Hermite with `n_quad=32` nodes is the default.  For fast prototyping use
`n_quad=16`.  Increase to 48-64 for high-accuracy runs.

## cvxpy Solver Order
Try CLARABEL first (fast interior-point); fall back to SCS (first-order) on
`cp.SolverError`.
