# UB-CDRO Replication — Agent Memory

## Project layout
```
src/          core modules (dgp, conditioning, risk, cutting_plane, models)
exp/          experiment scripts
tests/        unit / integration tests
data/         raw and processed data (git-tracked via data/.gitkeep)
results/      output artefacts
```

---

## Mathematical Framework

### Decision Problem

Choose α ∈ **Δ⁶** (probability simplex in R⁶, i.e., α ≥ 0, Σα_i = 1) to minimise
a distortion risk measure applied to the portfolio loss ℓ(α⊤Y):

    min_{α ∈ Δ⁶}  DR_h( ℓ(α⊤Y) )

Y ∈ R⁶ is the random outcome vector; x ∈ R³ is the covariate.

### Distortion Risk

    DR_h(Z) = Σ_i p̄_i · z_(i)

where z_(i) are losses sorted in ascending order and
p̄_i = h(F_i) − h(F_{i-1}),  F_i = Σ_{j≤i} p_j.

Both h1 and h2 must satisfy h(0)=0, h(1)=1, h non-decreasing, range ⊆ [0,1].

### Wasserstein Uncertainty Sets

- **Y-space norm: l1**  (dual norm: l∞)
- **X-space metric: l1**
- Wasserstein ball of radius δ around the empirical conditional distribution

### UB-CDRO Algorithm (high level)

1. **delta_min LP** — find the smallest feasible Wasserstein radius δ_min given
   per-sample weights v_i ∈ [ω₁, ω₂] = [0.05, 0.95].
2. **Radius upper bound**: δ_UB = δ_min + (1/10)·√(ln(100)/N)
   (finite-sample certificate at 99% confidence level)
3. **Cutting-plane loop** on (X_in, Y_in) with δ_UB:
   - Master problem: restricted LP/QP over α ∈ Δ⁶ with accumulated cuts
   - Subproblem (oracle): worst-case P in the Wasserstein ball
   - Terminate when upper_bound − lower_bound ≤ ψ_tol
4. Return α* from the final master problem.

---

## Key Modules (all under src/)

### dgp.py
- X1 ~ N(0.1, √10), X2 ~ N(0,1), X3 ~ N(0,1)
- Heteroscedastic covariance: Σ(x2) = L D(x2)² Lᵀ where D=diag(s(x2))
- `s_vec` returns shape (N,6) or (6,); all entries always positive (PSD guaranteed)
- Vectorised Y sampling: Y = m(X) + (L @ (s*Z).T).T; avoids per-obs Sigma
- `generate_conditional_samples` uses L1-ball rejection sampling inline (no
  import from conditioning.py to avoid circular deps)
- L is a **documented assumption** — the paper does not supply exact values
- Public names exported: `generate_samples`, `generate_conditional_samples`,
  `m`, `Sigma`, `gate`, `s_vec`, `X0`, `RADIUS`

### conditioning.py
- `X0 = [0.1, 0.1, 0.0]`,  `RADIUS = 1.2`  (L1 ball, **documented assumption**)
- `in_conditioning_set(x, x0)` → bool: ‖x − x0‖₁ ≤ RADIUS
- `boundary_distance(x, x0)` → float: |‖x − x0‖₁ − RADIUS|
  (equals RADIUS when x=x0; measures unsigned gap to the ball boundary)
- `split_samples(X, x0)` → (inside_mask, X_in, X_out)

### risk.py
- `h1(x) = x²`
- `h2(x) = (eˣ − 1) / (e − 1)`
- `distortion_risk(losses, probs, h)` — generic weights
- `empirical_distortion_risk(losses, h)` — uniform 1/N weights wrapper
- `distortion_weights(probs, h)` — returns sorted p̄ array
- `loss_linear(z) = −z`  (Lip=1); `loss_linear(−100) = 100`
- `loss_pwl(z) = max(−z, −2z + 78.2)` (Lip=2)
  - Breakpoint 78.2 is a **documented assumption** (≈ mean return of
    equal-weight portfolio at x0)
  - Function is convex (verified by midpoint test in test suite)

### cutting_plane.py
- `delta_min_lp(X_in, omega1, omega2)` → `(delta_min, v_opt)`
  - v_opt entries ∈ [0,1]; mean(v_opt) ∈ [omega1, omega2]
  - Returns `feasible=False` implicitly via exception / sentinel if X_in is empty
- `master_problem(Y_in, delta, omega1, omega2)` → `alpha` (shape (6,), on Δ⁶)
- `cutting_plane(X_in, Y_in, omega1, omega2, psi_tol)` → dict:
  ```python
  {
      "feasible": bool,
      "alpha": np.ndarray,          # shape (6,)
      "lower_bounds": list[float],
      "upper_bounds": list[float],
  }
  ```
  Returns `{"feasible": False}` immediately when X_in.shape[0] == 0.

### oracle.py (subproblem solver)
- SLSQP via `scipy.optimize.minimize`, 5 restarts (1 uniform + 4 Dirichlet)
- Constraints: sum(α)=1 (eq), α≥0 (ineq); bounds [(0,1)]*6
- `loss_lip` parameter stored but not consumed by optimiser
- Imports from src.risk and src.dgp; h_func/loss_func default to h1/loss_linear

### models.py
All five classes expose a uniform interface:

```python
alpha = ModelClass(**kwargs).fit(X, Y, x0)  # np.ndarray, shape (6,)
```

| Class   | Conditions on x? | Robust? | Notes |
|---------|-----------------|---------|-------|
| SAA     | No  | No  | Minimises empirical mean loss over Δ⁶ |
| CSAA    | Yes | No  | SAA on in-set samples; **uniform fallback** α=1/6·1 if set empty |
| UDRO    | No  | Yes | Wasserstein DRO with fixed unconditional radius |
| CDRO    | Yes | Yes | Conditional DRO with oracle radius |
| UBCDRO  | Yes | Yes | Conditional DRO with cutting-plane UB radius |

---

## Solver Configuration

Available (bundled with cvxpy 1.7.5):
- **CLARABEL** — primary (conic, accurate)
- **SCS** — fallback (first-order, robust)
- OSQP, SCIPY — also available; not preferred

Not available (no licence): MOSEK, GUROBI, CPLEX.

Pattern:
```python
prob.solve(solver=cp.CLARABEL)
if prob.status not in ("optimal", "optimal_inaccurate"):
    prob.solve(solver=cp.SCS)
```

---

## Hyperparameters and Budget Constraints

| Parameter | Value | Notes |
|-----------|-------|-------|
| omega1 | **0.05** | Lower bound on per-sample probability weight (**documented assumption**) |
| omega2 | **0.95** | Upper bound on per-sample probability weight (**documented assumption**) |
| psi_tol | 1e-4 (experiments), 1e-2 (tests) | Cutting-plane gap tolerance |
| MAX_ITER | 50 | Maximum cutting-plane iterations |
| UB-CDRO radius | δ_min + (1/10)·√(ln(100)/N) | 99% finite-sample certificate |
| Oracle sample size (N_ORACLE) | **50 000** | Computational budget |
| Monte Carlo replications | **20** | Computational budget |
| N_TEST | 50 000 | Out-of-sample test set size |

---

## Experiment scripts (exp/)

### Shared parameters across all experiments
- N_GRID = [50, 100, 150, 200, 300, 400]
- N_REPLICATIONS = 20, N_TEST = 50_000, N_ORACLE = 50_000
- OMEGA1=0.05, OMEGA2=0.95, PSI_TOL=1e-4, MAX_ITER=50
- Seed formula: 42 + 1000*rep + N (consistent across exp1, exp3)
- `matplotlib.use('Agg')` set before pyplot import
- All scripts add project root to `sys.path` via `__file__`
- `results/` dir created with `os.makedirs(RESULTS_DIR, exist_ok=True)`

### exp1_comparison.py  →  run_experiment1()
- 4 configs × 6 N × 20 reps = 480 training fits per model (2400 total)
- Single shared conditional test set (seed=9999) reused for all evaluations
- `_eval_risk(alpha, Y_test, h_func, loss_func)` calls `loss_func(Y_test, alpha)`
- Intermediate CSV saved after each N completes
- Outputs: exp1_results.csv, exp1_figure.png (2×2 grid, rows=distortion, cols=loss)

### exp2_algorithm.py  →  run_experiment2()
- Config: h1, loss_linear only
- Part 1: feasibility test patching `src.conditioning.RADIUS` to 1e-12
- Part 2: 4 N values × 10 reps; validates lb_nondecreasing and ub≥lb
- Part 3: N=20 correctness check vs scipy SLSQP on empirical DR objective
- Part 4: scalability profile (median runtime/iters per N from Part 2 data)
- Outputs: exp2_results.csv, exp2_convergence.png, exp2_scalability.png
- `CuttingPlaneResult` assumed attrs: converged, gap, gaps, n_iterations,
  lower_bounds, upper_bounds, objective, alpha

### exp3_convergence.py  →  run_experiment3()
- 2 configs: (h1, loss_linear) and (h1, loss_pwl)
- Two shared test sets: conditional (seed=8888) and marginal (seed=7777)
- Computes gap_cond, gap_marg, l2_to_oracle_cond, l2_to_oracle_marg per row
- Oracle row stored with N=NaN, gap_cond=0 / gap_marg=0 as baseline
- Outputs: exp3_results.csv, exp3_figure.png (2×3 grid: rows=config, cols=A/B/C)

### run_all.py
- Thin orchestrator: imports and calls each run_experiment*() function
- Uses `import exp.exp1_comparison as e1` etc.

---

## Testing Notes

- Test files live in `tests/`; each adds the project root to `sys.path` via
  `sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))`.
- All test function names start with `test_`.
- Fixed seeds are used for reproducibility.
- Sample sizes N ≤ 50 to keep total test runtime < 60 s.
- `pytest.skip()` used (not `assert`) when a seed produces < 2 in-set samples.
- No mocks — tests exercise real code paths.

---

## Conventions
- All RNGs: `np.random.default_rng(seed)`
- Comments marked `# Documented assumption` on values not supplied by the paper
- Python 3.12, numpy 1.26.4, scipy 1.14.1, cvxpy 1.7.5
