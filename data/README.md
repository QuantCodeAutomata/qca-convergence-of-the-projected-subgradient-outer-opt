# Data Directory

All experiments in this repository use **fully synthetic data** generated
on the fly from a known reference model.  No market data files are stored here.

## Reference model

- 1-D additive Brownian martingale: `dM̂_t = σ₀ dB_t`, σ₀ = 0.3
- Interval kernels: `q_x^{s,t} = N(x, σ₀²(t−s))` (analytic Gaussians)
- Time horizon: [0, 1]

## How data are generated

Each experiment script calls `src/reference_model.py` to:
1. Evaluate kernel variance for each sub-interval
2. Construct support grids via `src/supports.py`
3. Build feasible weight matrices via `src/constraints.py`

No files are read from or written to this directory during normal operation.
Raw Massive API market-data dumps must **never** be committed here (see `.gitignore`).
