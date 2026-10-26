# qx-Bass Multimarginal Weak Martingale Transport — Convergence of the Projected Subgradient

Implementation of the discretised multimarginal **q_x-Bass** calibration
framework, including the projected subgradient outer optimisation (Algorithm 3 /
Theorem 4.8), dual one-step weak martingale transport solver, and six
reproducibility experiments.

---

## Overview

The project tests the following theoretical claims numerically:

| Exp | Topic |
|---|---|
| 1 | Convergence of projected subgradient (outer loop) |
| 2 | Finite-support grid-refinement stability |
| 3 | Mesh-refinement approximation rate (O(√\|T\|) gap) |
| 4 | Direct calibration to partial payoff constraints |
| 5 | Relaxed calibration with inconsistent/noisy constraints |
| 6 | Parallelisation, decomposition, and kernel-rescaling robustness |

### Reference model

All experiments use a **1-D additive Brownian martingale**:

```
dM̂_t = σ₀ dB_t,  σ₀ = 0.3,  [t₀, t₁] = [0, 1]
```

Interval kernels are analytic Gaussians: `q_x^{(i)} = N(x, σ₀² hᵢ)`.

---

## Repository Structure

```
qca-…/
├── data/               # Synthetic only — generated on the fly (no raw market data)
│   └── README.md
├── src/                # Core library
│   ├── reference_model.py      # σ̂ and interval kernel q_x^{s,t}
│   ├── supports.py             # Support-grid generation + nesting checks
│   ├── constraints.py          # Feasible-set K^ε (row-stochastic, nonneg, convex-order)
│   ├── one_step_dual.py        # C_q-transform, dual objective, Brenier step
│   ├── outer_solver.py         # Projected subgradient iterations
│   ├── bass_interpolation.py   # Continuous-time interpolation diagnostics
│   └── diagnostics.py          # Convergence plots and residual tracking
├── exp/                # Experiment scripts
│   ├── exp_1_convergence.py
│   ├── exp_2_grid_refinement.py
│   ├── exp_3_mesh_refinement.py
│   ├── exp_4_partial_calibration.py
│   ├── exp_5_relaxed_calibration.py
│   └── exp_6_parallelization.py
├── tests/              # pytest test suite (37 tests, all passing)
├── results/            # Saved plots, JSON metrics, and RESULTS.md
├── README.md
└── requirements.txt
```

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Key dependencies: `numpy`, `scipy`, `cvxpy`, `POT` (Python Optimal Transport),
`joblib`, `matplotlib`, `pytest`.

---

## Running Experiments

```bash
# Run all experiments sequentially
python exp/exp_1_convergence.py
python exp/exp_2_grid_refinement.py
python exp/exp_3_mesh_refinement.py
python exp/exp_4_partial_calibration.py
python exp/exp_5_relaxed_calibration.py
python exp/exp_6_parallelization.py
```

All outputs (PNG plots + JSON metrics) are written to `results/`.

---

## Running Tests

```bash
pytest tests/ -v
```

37 tests pass in ≈ 1.2 s.

---

## Results Summary

See [`results/RESULTS.md`](results/RESULTS.md) for full tables and conclusions.
Highlights:
- **Exp 1**: Serial and parallel solutions are bit-identical; F monotone.
- **Exp 4**: Call-price constraint residuals at machine-ε (1.7 × 10⁻¹⁶).
- **Exp 6**: Decomposition exact (0.00 error); rescaling error 1.5 × 10⁻⁴.

---

## Mathematical Background

Custom modules (no off-the-shelf equivalent):
- **`one_step_dual.py`** – C_q-transform via Gauss-Hermite quadrature, dual
  objective, fixed-point Brenier step in 1-D
- **`outer_solver.py`** – Projected subgradient with harmonic/√(k+1) step sizes
- **`bass_interpolation.py`** – q_x-Bass continuous-time interpolation
  diagnostics

Standard libraries used:
- **`cvxpy`** – projection QPs onto K^ε (OSQP solver)
- **`POT`** – Wasserstein distances between recovered discrete marginals
- **`joblib`** – parallel intervalwise one-step solves
