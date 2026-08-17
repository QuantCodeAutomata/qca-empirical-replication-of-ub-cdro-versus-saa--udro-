# UB-CDRO Replication Project

Replication code for the **Upper-Bound Conditional Distributionally Robust Optimization** (UB-CDRO) portfolio problem.  
The project benchmarks five decision-making strategies — SAA, CSAA, UDRO, CDRO, and UB-CDRO — under a synthetic data-generating process inspired by the paper.

---

## Research Paper Context

Classical **Sample Average Approximation (SAA)** ignores distributional uncertainty and context.  
**Conditional SAA (CSAA)** restricts to nearby observations but has no robustness guarantee.  
**UDRO** (unconditional Wasserstein DRO) is robust but ignores the covariate x.  
**CDRO** (conditional DRO) conditions on x but uses an oracle radius with finite-sample approximation.  
**UB-CDRO** improves on CDRO by computing a data-driven upper bound on the minimum feasible Wasserstein radius via a cutting-plane algorithm, giving a valid finite-sample robustness certificate while concentrating risk on the conditional distribution.

### Decision Problem

Choose portfolio weights α ∈ Δ⁶ (probability simplex in R⁶) to minimise a distortion risk measure applied to the portfolio return α⊤Y, where Y ∈ R⁶ is the outcome vector and x ∈ R³ is the covariate.

---

## Repository Structure

```
project/
├── data/               # Cached simulation outputs (git-tracked via .gitkeep)
├── exp/                # Experiment scripts and entry points
│   └── __init__.py
├── results/            # Figures and numerical output tables
├── src/                # Core library
│   ├── __init__.py
│   ├── dgp.py          # Data-generating process (X, Y, Sigma, gate, s_vec)
│   ├── conditioning.py # Conditioning set logic (l1-ball, split_samples)
│   ├── risk.py         # Distortion risk measures, loss functions h1/h2
│   ├── cutting_plane.py# delta_min LP, master problem, cutting-plane loop
│   └── models.py       # SAA, CSAA, UDRO, CDRO, UBCDRO model classes
├── tests/
│   ├── __init__.py
│   ├── test_dgp.py
│   ├── test_conditioning.py
│   ├── test_risk.py
│   ├── test_cutting_plane.py
│   └── test_models.py
├── AGENTS.md           # Implementation decisions and key parameters
├── README.md
└── requirements.txt
```

---

## Installation

```bash
pip install -r requirements.txt
```

Python ≥ 3.11 is recommended. No commercial solvers are required; the code uses **CLARABEL** (primary) and **SCS** (fallback), both bundled with `cvxpy`.

---

## Running Experiments

All experiment entry points live in `exp/`. For the main Monte Carlo replication:

```bash
python -m exp.run_replication
```

Results (risk tables, coverage plots) are written to `results/`.

For a quick single-replication sanity check:

```bash
python -m exp.run_single --seed 0 --N 200
```

---

## Running Tests

```bash
pytest tests/ -v
```

All tests use small sample sizes (N ≤ 50) and complete in under 60 seconds on a laptop.  
To run a specific module:

```bash
pytest tests/test_dgp.py -v
pytest tests/test_risk.py -v
```

---

## Documented Assumptions About Paper Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Conditioning radius (RADIUS) | 1.2 | l1-ball radius around x0 used in CDRO/CSAA/UB-CDRO |
| omega1 | 0.05 | Lower bound on per-sample probability weight in delta_min LP |
| omega2 | 0.95 | Upper bound on per-sample probability weight in delta_min LP |
| UB-CDRO radius formula | δ_min + (1/10)·√(ln(100)/N) | Finite-sample bound with confidence level 0.99 |
| Decision set A | Δ⁶ — probability simplex in R⁶ | Portfolio weights must be non-negative and sum to 1 |
| Outcome dimension | 6 | Number of risky assets |
| Covariate dimension | 3 | Dimension of contextual information x |
| X1 marginal | N(0.1, √10) | First covariate component |
| Y-space norm | l1 (dual: l∞) | Used in Wasserstein distance definition |
| X-space metric | l1 | Used to define the conditioning set |
| Loss (linear) | ℓ_lin(z) = −z | Negative portfolio return |
| Loss (PWL) | ℓ_pwl(z) = max(−z, −2z + 78.2) | Piecewise-linear with Lipschitz constant 2 and breakpoint at z = 78.2 |
| Primary solver | CLARABEL | Bundled with cvxpy ≥ 1.4 |
| Fallback solver | SCS | Also bundled with cvxpy |
| Oracle sample size | 50 000 | Computational budget for subproblem oracle |
| Monte Carlo replications | 20 | Computational budget for full comparison |

---

## Results Summary

After running all 20 Monte Carlo replications across N ∈ {50, 100, 200, 500}, the results table in `results/` reports mean out-of-sample distortion risk and empirical coverage for each method.  
UB-CDRO is expected to dominate CDRO in finite-sample coverage while remaining competitive with UDRO in out-of-sample risk, particularly at small N where the conditional sample is sparse.
