"""Cutting-plane algorithm for Union-Ball Conditional Distortion Risk Optimization.

This module implements the UB-CDRO cutting-plane scheme from the paper, including:

1. ``compute_delta_min`` — Proposition 1 LP to find the minimum feasible Wasserstein radius.
2. ``initialize_scenario`` — construct an initial feasible scenario (p, delta, pbar) in V_+.
3. ``solve_master_problem`` — lower-bound LP/epigraph master problem over current scenarios.
4. ``solve_adversarial_problem`` — upper-bound adversarial subproblem for the worst-case measure.
5. ``solve_ubcdro`` — the full cutting-plane loop.

.. note::
    Custom — Context7 found no library equivalent for the union-ball conditional DRO
    cutting-plane algorithm.  All components are implemented from scratch following
    the paper's Theorem 3, Proposition 1, and Algorithm 1.

Mathematical setting
--------------------
* Decision set A = {α ∈ R^6_+ : Σ_i α_i = 1}  (documented assumption — simplex).
* Y-space norm: ℓ1, dual norm: ℓ∞, so ‖α‖_* = ‖α‖_∞.
* X-space metric D_X: ℓ1 norm.
* N_ω = [ω₁, ω₂] = [0.05, 0.95]  (documented assumption).
* δ₀ = 100/N for UDRO/CDRO  (documented assumption from paper).
* UB-CDRO radius = δ_min + (1/10)√(ln(100)/N)  (documented assumption).
* Linear loss ℓ(z) = −z, Lip = 1, ‖h'_−‖_∞ = 2 (h1) or e/(e−1) (h2).
* PWL loss ℓ(z) = max(−z, −2z + 78.2), Lip = 2.

Admissible set V_+ constraints
--------------------------------
Given ε with 1/ε ∈ [ω₁, ω₂], i.e. ε ∈ [1/ω₂, 1/ω₁]:

    p_i ∈ [0, ε/N],   Σ_i p_i = 1
    v_i = N p_i / ε   ∈ [0, 1]   (in-set assignment weights)
    δ ≥ 0
    δ ≥ (1/N)(Σ_{i∉N} v_i d_i + Σ_{i∈N} (1 − v_i) d_i)

The distortion risk term for sorted losses r_{(1)} ≤ … ≤ r_{(N)} is

    ρ^h(p) = Σ_{k=1}^{N} p̄_k r_{(k)},
    p̄_k = h(F_k) − h(F_{k−1}),   F_k = Σ_{j≤k} p_{(j)}.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
from scipy.optimize import linprog

from src.conditioning import boundary_distance, in_conditioning_set


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class CuttingPlaneResult:
    """Results from one run of the UB-CDRO cutting-plane algorithm.

    Attributes
    ----------
    alpha : np.ndarray
        Optimal portfolio weights (simplex), shape (6,).
    obj_value : float
        Final upper-bound objective (best primal feasible value found).
    lower_bounds : list[float]
        Lower-bound values l_j^b at each iteration.
    upper_bounds : list[float]
        Upper-bound values u_j^b at each iteration.
    n_iterations : int
        Number of cutting-plane iterations executed.
    final_gap : float
        u_j^b − l_j^b at termination.
    delta_min : float
        Minimum feasible Wasserstein radius from Proposition 1.
    feasible : bool
        False if the UB-CDRO problem is declared infeasible (radius < delta_min).
    runtime : float
        Wall-clock seconds elapsed.
    n_scenarios : int
        Number of scenarios in the final scenario set.
    """

    alpha: np.ndarray
    obj_value: float
    lower_bounds: list[float] = field(default_factory=list)
    upper_bounds: list[float] = field(default_factory=list)
    n_iterations: int = 0
    final_gap: float = float("inf")
    delta_min: float = 0.0
    feasible: bool = True
    runtime: float = 0.0
    n_scenarios: int = 0


# ---------------------------------------------------------------------------
# Proposition 1 LP — feasibility threshold δ_min
# ---------------------------------------------------------------------------

def compute_delta_min(
    X: np.ndarray,
    inside: np.ndarray,
    distances: np.ndarray,
    omega1: float,
    omega2: float,
) -> tuple[float, np.ndarray]:
    """Compute the minimum feasible Wasserstein radius δ_min (Proposition 1).

    Solves the LP

        min   (1/N) [Σ_{i∉N} v_i d_i  +  Σ_{i∈N} (1 − v_i) d_i]
        s.t.  0 ≤ v_i ≤ 1  ∀i
              ω₁ ≤ (1/N) Σ_i v_i ≤ ω₂

    where d_i = ‖X_i − x0‖₁ − 1.2| is the boundary distance of sample i.

    Parameters
    ----------
    X : np.ndarray
        Covariates, shape (N, 3).  Used only for N.
    inside : np.ndarray
        Boolean mask, shape (N,).  True if X_i ∈ N.
    distances : np.ndarray
        Boundary distances d_i, shape (N,).
    omega1 : float
        Lower bound for (1/N) Σ v_i.
    omega2 : float
        Upper bound for (1/N) Σ v_i.

    Returns
    -------
    delta_min : float
        Minimum feasible radius.
    v_opt : np.ndarray
        Optimal v vector, shape (N,).
    """
    # Custom — Context7 found no library equivalent (Proposition 1, paper).
    N = len(inside)
    inside = np.asarray(inside, dtype=bool)
    d = np.asarray(distances, dtype=float)

    # Objective coefficients c such that c^T v = (1/N) [objective]
    # For i outside N (inside=False): contribution is  (1/N) * v_i * d_i
    # For i inside N  (inside=True):  contribution is  (1/N) * (1 - v_i) * d_i
    #   = (1/N) * d_i - (1/N) * v_i * d_i
    # Constant term = (1/N) * Σ_{inside} d_i  (not optimised over)
    c_v = np.where(inside, -(1.0 / N) * d, (1.0 / N) * d)
    const = float(np.sum(d[inside]) / N)

    # Constraints: v in [0,1], ω₁ ≤ mean(v) ≤ ω₂
    v = cp.Variable(N)
    constraints = [
        v >= 0,
        v <= 1,
        cp.sum(v) / N >= omega1,
        cp.sum(v) / N <= omega2,
    ]
    prob = cp.Problem(cp.Minimize(c_v @ v), constraints)
    _solve_with_fallback(prob)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        warnings.warn(
            f"delta_min LP status: {prob.status}. Returning 0.",
            RuntimeWarning,
            stacklevel=2,
        )
        return 0.0, np.full(N, 0.5)

    v_opt = np.clip(v.value, 0.0, 1.0)
    delta_min = float(prob.value) + const
    return max(delta_min, 0.0), v_opt


# ---------------------------------------------------------------------------
# Scenario initialisation
# ---------------------------------------------------------------------------

def initialize_scenario(
    v_opt: np.ndarray,
    distances: np.ndarray,
    inside: np.ndarray,
    h_func,
    N: int,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Build the initial feasible scenario (p, δ, p̄) in V_+ from the δ_min LP.

    Given the optimiser v* from the Proposition 1 LP, we set

        ε_inv = (1/N) Σ v*_i      (so 1/ε = ε_inv; must be in [ω₁, ω₂])
        p_i   = v*_i / (N · ε_inv)  = v*_i / Σ v*_j

    which satisfies p_i ≥ 0, p_i ≤ ε/N = 1/(N ε_inv), and Σ p_i = 1.

    The initialisation radius δ_init is the δ_min value, ensuring feasibility.

    Parameters
    ----------
    v_opt : np.ndarray
        Optimal v vector from delta_min LP, shape (N,).
    distances : np.ndarray
        Boundary distances, shape (N,).
    inside : np.ndarray
        Boolean in-set mask, shape (N,).
    h_func : callable
        Distortion function h.
    N : int
        Training sample size.

    Returns
    -------
    p_init : np.ndarray
        Initial probability weights, shape (N,).
    delta_init : float
        Initial Wasserstein radius (= δ_min).
    pbar_init : np.ndarray
        Distortion-adjusted weights for the initial scenario, shape (N,).
    """
    # Custom — Context7 found no library equivalent.
    v_opt = np.clip(v_opt, 0.0, 1.0)
    total_v = np.sum(v_opt)
    if total_v < 1e-10:
        # Fallback: uniform weights inside conditioning set, or fully uniform
        in_idx = np.where(inside)[0]
        p_init = np.full(N, 1.0 / N)
        if len(in_idx) > 0:
            p_init[:] = 0.0
            p_init[in_idx] = 1.0 / len(in_idx)
    else:
        p_init = v_opt / total_v  # normalized so sum = 1

    # Compute delta_init from these p weights
    epsilon_inv = total_v / N  # 1/epsilon
    if epsilon_inv < 1e-10:
        epsilon_inv = 1.0
    v_from_p = N * p_init * epsilon_inv  # = v*_i (reconstructed)
    v_from_p = np.clip(v_from_p, 0.0, 1.0)
    d = np.asarray(distances, dtype=float)
    in_mask = np.asarray(inside, dtype=bool)
    delta_init = float(
        np.sum(d[~in_mask] * v_from_p[~in_mask])
        + np.sum(d[in_mask] * (1.0 - v_from_p[in_mask]))
    ) / N

    # Compute distortion-adjusted weights pbar for the sorted order
    pbar_init = _compute_pbar(p_init, h_func)
    return p_init, max(delta_init, 0.0), pbar_init


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _solve_with_fallback(prob: cp.Problem) -> None:
    """Solve a cvxpy problem with CLARABEL; fall back to SCS on failure."""
    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
    except Exception:
        pass
    if prob.status not in ("optimal", "optimal_inaccurate"):
        try:
            prob.solve(solver=cp.SCS, verbose=False, eps=1e-5)
        except Exception:
            pass


def _compute_pbar(p: np.ndarray, h_func) -> np.ndarray:
    """Compute distortion-adjusted weights p̄ for unsorted probability vector p.

    Sorts by rank implied by p itself (which tracks original indices), but here
    p is already in original-index order.  We return p̄ in *original* index order.

    Parameters
    ----------
    p : np.ndarray
        Probability weights in original sample index order, shape (N,).
    h_func : callable
        Distortion function.

    Returns
    -------
    np.ndarray
        Distortion weights in original index order, shape (N,).
    """
    # Sort indices by their probability (descending → high-weight = high quantile)
    # Actually pbar depends on the *sorted loss* order, not p order.
    # At the time of scenario initialisation we don't have losses yet.
    # We therefore store p (and compute pbar later per master iteration).
    # For initialisation we use p itself as a proxy (uniform distortion).
    # The master problem uses explicit pbar_i * r_i, so correctness is ensured.
    return np.array(p, dtype=float)


def _losses_from_alpha(alpha: np.ndarray, Y: np.ndarray, loss_func) -> np.ndarray:
    """Compute realised portfolio losses for a given alpha.

    Parameters
    ----------
    alpha : np.ndarray
        Portfolio weights, shape (6,).
    Y : np.ndarray
        Returns matrix, shape (N, 6).
    loss_func : callable
        Loss function ell(z).

    Returns
    -------
    np.ndarray
        Shape (N,) losses r_i = ell(Y_i^T α).
    """
    returns = Y @ alpha  # shape (N,)
    return loss_func(returns)


# ---------------------------------------------------------------------------
# Master problem (lower bound)
# ---------------------------------------------------------------------------

def solve_master_problem(
    scenarios: list[dict],
    Y: np.ndarray,
    loss_func,
    loss_lip: float,
    h_deriv_sup: float,
) -> tuple[np.ndarray, float]:
    """Solve the lower-bound master problem over the current finite scenario set.

    The master LP/SOCP is

        min_{α ∈ Δ, t}  t
        s.t.  t ≥ Σ_i p̄^j_i · ℓ(Y_i^T α) + Lip · ‖h'_−‖_∞ · δ^j · ‖α‖_∞
              for each scenario j ∈ U_j

    where α is constrained to the probability simplex.

    Because the loss is linear (ℓ(z) = −z) or piecewise linear (ℓ(z) = max(−z, −2z+c)),
    the term Σ_i p̄_i · ℓ(Y_i^T α) is linear or piecewise-linear in α.
    The regulariser Lip · δ^j · ‖α‖_∞ is convex.

    We use a cvxpy formulation.

    Parameters
    ----------
    scenarios : list[dict]
        Each dict has keys ``'pbar'`` (np.ndarray, shape N) and ``'delta'`` (float).
    Y : np.ndarray
        Shape (N, 6).
    loss_func : callable
        Loss function ell.
    loss_lip : float
        Lipschitz constant of ell.
    h_deriv_sup : float
        ‖h'_−‖_∞ of the distortion function.

    Returns
    -------
    alpha_opt : np.ndarray
        Shape (6,) optimal portfolio on the simplex.
    t_opt : float
        Optimal epigraph value (lower bound).
    """
    # Custom — Context7 found no library equivalent (paper Algorithm 1 master step).
    N, d = Y.shape
    alpha = cp.Variable(d, nonneg=True)
    t = cp.Variable()

    constraints = [cp.sum(alpha) == 1]
    reg_coeff = loss_lip * h_deriv_sup  # scalar

    for sc in scenarios:
        pbar = sc["pbar"]  # shape (N,)
        delta_j = float(sc["delta"])

        # Σ_i pbar_i * ell(Y_i^T alpha):
        # For linear loss: pbar @ (-Y @ alpha) = -(pbar @ Y) @ alpha
        # For PWL loss:   pbar @ max(-Y@alpha, -2*Y@alpha+78.2)
        #   = max over each i: pbar_i * max(-r_i, -2r_i+78.2)
        #   Since we're summing: sum_i pbar_i * max(-r_i, ...)
        #   Introduce auxiliary variable u_i >= pbar_i*(-r_i), u_i >= pbar_i*(-2*r_i+78.2)
        #   Then: t >= sum u_i + reg * ||alpha||_inf

        # We unify by noting ell(z) = max(-z, -2z+c):
        # pbar_i * ell(Y_i^T alpha) can be handled with per-sample epigraph vars.
        # But that creates N extra vars per scenario, expensive.
        # Instead, use the fact that:
        # Σ_i pbar_i ell(r_i) = max(Σ_i pbar_i(-r_i), Σ_i pbar_i(-2r_i+78.2))
        # ONLY if pbar_i > 0, which is not generally true.
        # This is not valid in general (sum of maxima ≠ max of sums).

        # Correct approach: introduce per-sample auxiliary variables.
        # u_i >= pbar_i * piece_k(r_i) for each piece k.
        # This adds N variables per scenario but is exact.

        # For efficiency, pre-compute Y-weighted terms:
        # r_i = Y_i @ alpha (returns vector for scenario)
        r = Y @ alpha  # shape (N,)

        # Linear piece: pbar_i * (-r_i) = -pbar_i * (Y_i @ alpha)
        lin_term = pbar @ (-Y @ alpha)  # scalar (linear in alpha)

        if _is_linear_loss(loss_func):
            # ell(z) = -z: only linear piece
            scenario_obj = lin_term
        else:
            # PWL loss: max(-r, -2r+78.2) per sample
            # Σ_i pbar_i * max(-r_i, -2r_i+78.2)
            # = Σ_i pbar_i * (-r_i) + Σ_i pbar_i * max(0, -r_i + 78.2)
            # = lin_term + Σ_i pbar_i * max(0, -(Y_i@alpha) + 78.2)
            # Use cvxpy: pbar_i * cp.pos(-r_i + 78.2) summed
            extra = cp.sum(cp.multiply(pbar, cp.pos(-r + 78.2)))
            scenario_obj = lin_term + extra

        # Regularisation: reg_coeff * delta_j * ||alpha||_inf
        reg_term = reg_coeff * delta_j * cp.norm_inf(alpha)
        constraints.append(t >= scenario_obj + reg_term)

    prob = cp.Problem(cp.Minimize(t), constraints)
    _solve_with_fallback(prob)

    if prob.status not in ("optimal", "optimal_inaccurate") or alpha.value is None:
        # Fallback: uniform portfolio
        return np.full(d, 1.0 / d), float("inf")

    alpha_opt = np.clip(alpha.value, 0.0, 1.0)
    alpha_opt /= alpha_opt.sum()
    return alpha_opt, float(t.value)


def _is_linear_loss(loss_func) -> bool:
    """Return True if loss_func is the linear loss ell(z) = -z."""
    test = np.array([0.0, 1.0, -1.0])
    try:
        result = loss_func(test)
        return np.allclose(result, -test)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Adversarial problem (upper bound)
# ---------------------------------------------------------------------------

def solve_adversarial_problem(
    alpha: np.ndarray,
    Y: np.ndarray,
    inside: np.ndarray,
    distances: np.ndarray,
    h_func,
    loss_func,
    loss_lip: float,
    h_deriv_sup: float,
    omega1: float,
    omega2: float,
    N: int,
) -> tuple[float, np.ndarray, float, np.ndarray]:
    """Solve the upper-bound adversarial subproblem for a given portfolio α.

    For fixed sorted-loss order implied by α, finds the worst-case distribution
    (p, δ) ∈ V_+ that maximises

        ρ^h(p) + Lip · ‖h'_−‖_∞ · δ · ‖α‖_∞

    **Fast approach** — For a fixed K (number of samples with nonzero weight),
    the optimal worst-case distribution concentrates weight 1/K on the K samples
    with the highest losses (tail concentration maximises distortion risk for
    convex h).  We enumerate K over all valid integers in the ε_inv range
    [ω₁, ω₂] — i.e. K ∈ {max(1,⌈ω₁N⌉), …, ⌊ω₂N⌋} — and for each K pick the
    best selection of K samples optimising the sum of distortion risk and the
    δ penalty.

    For the δ penalty, the induced selection weights are v_i = 1 if selected,
    0 if not, so:

        δ(S) = (1/N)[Σ_{i∉N, i∈S} d_i  +  Σ_{i∈N, i∉S} d_i]

    Because the δ term penalises out-of-set selections and rewards in-set
    selections, the optimal K-sample selection may not be exactly the top-K
    by loss.  We handle this by computing, for each K, the optimal selection
    greedily: score each sample by its marginal contribution to (distortion +
    delta) and pick the top-K by score.

    Parameters
    ----------
    alpha : np.ndarray
        Current portfolio, shape (6,).
    Y : np.ndarray
        Shape (N, 6).
    inside : np.ndarray
        Boolean in-set mask, shape (N,).
    distances : np.ndarray
        Boundary distances d_i, shape (N,).
    h_func : callable
        Distortion function h.
    loss_func : callable
        Loss function ell.
    loss_lip : float
        Lipschitz constant of ell.
    h_deriv_sup : float
        ‖h'_−‖_∞.
    omega1 : float
        Lower bound on 1/ε.
    omega2 : float
        Upper bound on 1/ε.
    N : int
        Number of training samples.

    Returns
    -------
    upper_bound : float
        Adversarial objective value.
    p_opt : np.ndarray
        Optimal probability weights, shape (N,), in original index order.
    delta_opt : float
        Optimal Wasserstein radius.
    pbar_opt : np.ndarray
        Distortion weights in original index order, shape (N,).
    """
    # Custom — Context7 found no library equivalent (paper adversarial subproblem).
    # Fast numpy implementation: enumerate candidate K values.
    losses = _losses_from_alpha(alpha, Y, loss_func)  # shape (N,)
    inside = np.asarray(inside, dtype=bool)
    distances = np.asarray(distances, dtype=float)

    alpha_inf = float(np.max(np.abs(alpha)))
    reg_coeff = loss_lip * h_deriv_sup * alpha_inf

    # Valid K range: eps_inv = K/N must be in [omega1, omega2]
    K_min = max(1, int(np.ceil(omega1 * N)))
    K_max = max(K_min, int(np.floor(omega2 * N)))
    K_max = min(K_max, N)

    # Sort losses ascending; work in sorted order throughout
    sort_idx = np.argsort(losses)           # ascending sort
    r_sorted = losses[sort_idx]             # sorted losses
    inside_sorted = inside[sort_idx]        # in-set flags sorted by loss
    d_sorted = distances[sort_idx]          # distances sorted by loss

    # Precompute cumulative d sums for inside/outside in sorted order
    d_in_total = float(np.sum(d_sorted[inside_sorted]))  # total in-set distance

    best_obj = -np.inf
    best_K = K_min
    best_selected_sorted = np.zeros(N, dtype=bool)
    best_delta = 0.0

    # For each K: enumerate candidate selections
    # The simplest selection is top-K by loss (indices N-K to N-1 in sorted order)
    # We also try a score-adjusted selection that accounts for the delta penalty.
    for K in range(K_min, K_max + 1):
        eps_inv = K / N
        # Distortion weights for K uniform samples
        idxs = np.arange(1, K + 1, dtype=float)
        cum_probs = idxs / K
        cum_probs_prev = (idxs - 1) / K
        pbar_K = h_func(cum_probs) - h_func(cum_probs_prev)  # shape (K,)
        # pbar_K[0] is weight for smallest of the K selected losses,
        # pbar_K[K-1] is weight for largest.

        # Candidate 1: top-K by loss (indices [N-K, N-1] in sorted order)
        sel_top = np.zeros(N, dtype=bool)
        sel_top[N - K:] = True
        r_sel_top = r_sorted[sel_top]  # shape (K,), already sorted ascending
        dr_top = float(np.dot(pbar_K, r_sel_top))
        # delta for top-K selection:
        # v_i = 1 for selected, 0 for not-selected
        # delta = (1/N)[Σ_{out,selected} d + Σ_{in,not-selected} d]
        out_sel = sel_top & ~inside_sorted
        in_not_sel = ~sel_top & inside_sorted
        delta_top = float(np.sum(d_sorted[out_sel]) + np.sum(d_sorted[in_not_sel])) / N
        obj_top = dr_top + reg_coeff * delta_top

        # Candidate 2: score-adjusted selection
        # Marginal distortion contribution of sample i when added to top-K:
        # roughly pbar_K[-1] * r_i for samples near the tail.
        # Adjusted score: pbar_K[-1] * r_i - reg_coeff * (d_i/N) if outside
        #                                                + (d_i/N) if inside (saves delta)
        # Simple greedy: score_i = r_i - (reg_coeff/N) * delta_sign_i
        #   where delta_sign_i = d_i if outside, -d_i if inside
        delta_penalty = np.where(inside_sorted, -d_sorted, d_sorted) * (reg_coeff / N)
        # Add constant from non-selected in-set
        score = r_sorted - delta_penalty  # higher = more beneficial to select
        sel_score_idx = np.argsort(score)[-K:]  # top-K by score
        sel_score = np.zeros(N, dtype=bool)
        sel_score[sel_score_idx] = True
        # Distortion risk for sel_score: sort the K selected losses
        r_sel_score = np.sort(r_sorted[sel_score])
        dr_score = float(np.dot(pbar_K, r_sel_score))
        out_sel_s = sel_score & ~inside_sorted
        in_not_sel_s = ~sel_score & inside_sorted
        delta_score = float(np.sum(d_sorted[out_sel_s]) + np.sum(d_sorted[in_not_sel_s])) / N
        obj_score = dr_score + reg_coeff * delta_score

        # Pick better candidate
        if obj_top >= obj_score:
            obj_K = obj_top
            sel_K = sel_top
            delta_K = delta_top
        else:
            obj_K = obj_score
            sel_K = sel_score
            delta_K = delta_score

        if obj_K > best_obj:
            best_obj = obj_K
            best_K = K
            best_selected_sorted = sel_K.copy()
            best_delta = delta_K

    # Reconstruct best probability vector in ORIGINAL index order
    p_sorted = np.zeros(N)
    p_sorted[best_selected_sorted] = 1.0 / best_K

    p_opt = np.zeros(N)
    p_opt[sort_idx] = p_sorted  # map back to original indices

    pbar_opt = _compute_pbar_from_p(p_opt, losses, h_func)

    if best_obj == -np.inf:
        # Fallback: uniform
        p_opt = np.full(N, 1.0 / N)
        best_obj = float(_evaluate_distortion_risk(losses, p_opt, h_func))
        best_delta = 0.0
        pbar_opt = _compute_pbar_from_p(p_opt, losses, h_func)

    return best_obj, p_opt, best_delta, pbar_opt


def _evaluate_distortion_risk(
    losses: np.ndarray, p: np.ndarray, h_func
) -> float:
    """Evaluate distortion risk for given (unsorted) p and losses."""
    from src.risk import distortion_risk as dr
    return dr(losses, p, h_func)


def _compute_pbar_from_p(
    p: np.ndarray, losses: np.ndarray, h_func
) -> np.ndarray:
    """Compute distortion-adjusted weights p̄ in original index order.

    Parameters
    ----------
    p : np.ndarray
        Probability weights in original index order, shape (N,).
    losses : np.ndarray
        Losses in original index order, shape (N,).
    h_func : callable
        Distortion function.

    Returns
    -------
    np.ndarray
        p̄ in original index order, shape (N,).
    """
    sort_idx = np.argsort(losses)
    p_sorted = p[sort_idx]
    cumprobs = np.cumsum(p_sorted)
    cumprobs_prev = np.concatenate([[0.0], cumprobs[:-1]])
    pbar_sorted = h_func(cumprobs) - h_func(cumprobs_prev)
    pbar_sorted = np.clip(pbar_sorted, 0.0, None)
    # Map back
    pbar_orig = np.empty_like(pbar_sorted)
    pbar_orig[sort_idx] = pbar_sorted
    return pbar_orig


# ---------------------------------------------------------------------------
# Full cutting-plane algorithm
# ---------------------------------------------------------------------------

def solve_ubcdro(
    X: np.ndarray,
    Y: np.ndarray,
    h_func,
    loss_func,
    loss_lip: float,
    h_deriv_sup: float,
    omega1: float = 0.05,
    omega2: float = 0.95,
    psi_tol: float = 1e-4,
    max_iter: int = 50,
    verbose: bool = False,
) -> CuttingPlaneResult:
    """Run the full UB-CDRO cutting-plane algorithm.

    Iterates between a lower-bound master problem and an upper-bound adversarial
    subproblem until the duality gap u_j - l_j ≤ psi_tol.

    Parameters
    ----------
    X : np.ndarray
        Covariate matrix, shape (N, 3).
    Y : np.ndarray
        Return matrix, shape (N, 6).
    h_func : callable
        Distortion function h : [0,1] → [0,1].
    loss_func : callable
        Loss function ell(z).
    loss_lip : float
        Lipschitz constant of ell.
    h_deriv_sup : float
        ‖h'_−‖_∞ of h.
    omega1 : float
        Lower bound for 1/ε (ε_inv); default 0.05.
    omega2 : float
        Upper bound for 1/ε; default 0.95.
    psi_tol : float
        Convergence tolerance on the duality gap; default 1e-4.
    max_iter : int
        Maximum number of cutting-plane iterations; default 50.
    verbose : bool
        Print iteration diagnostics if True.

    Returns
    -------
    CuttingPlaneResult
        Contains the optimal portfolio, objective, bound trajectories, and metadata.
    """
    # Custom — Context7 found no library equivalent (paper Algorithm 1).
    t0 = time.time()
    N = len(X)
    inside = in_conditioning_set(X)
    distances = boundary_distance(X)

    # Step 1: Compute delta_min (Proposition 1 LP)
    delta_min, v_opt = compute_delta_min(X, inside, distances, omega1, omega2)

    # Step 2: Compute UB-CDRO radius
    import math
    ubcdro_radius = delta_min + (1.0 / 10.0) * math.sqrt(math.log(100) / N)

    # Step 3: Check feasibility (radius >= delta_min is always True by construction)
    if ubcdro_radius < delta_min - 1e-10:
        warnings.warn(
            f"UB-CDRO infeasible: radius {ubcdro_radius:.4e} < delta_min {delta_min:.4e}",
            RuntimeWarning,
            stacklevel=2,
        )
        alpha_fallback = np.full(Y.shape[1], 1.0 / Y.shape[1])
        return CuttingPlaneResult(
            alpha=alpha_fallback,
            obj_value=float("inf"),
            feasible=False,
            delta_min=delta_min,
            runtime=time.time() - t0,
        )

    # Step 4: Initialise scenario set
    p_init, delta_init, pbar_init = initialize_scenario(
        v_opt, distances, inside, h_func, N
    )
    # Recompute pbar with correct losses using uniform alpha as starting guess
    alpha_uniform = np.full(Y.shape[1], 1.0 / Y.shape[1])
    losses_init = _losses_from_alpha(alpha_uniform, Y, loss_func)
    pbar_init = _compute_pbar_from_p(p_init, losses_init, h_func)

    scenarios: list[dict] = [{"pbar": pbar_init, "delta": delta_init}]

    lower_bounds: list[float] = []
    upper_bounds: list[float] = []
    best_alpha = alpha_uniform.copy()
    best_ub = float("inf")

    for it in range(max_iter):
        # Step 5: Solve master problem (lower bound)
        alpha_j, lb_j = solve_master_problem(
            scenarios, Y, loss_func, loss_lip, h_deriv_sup
        )

        # Step 6: Solve adversarial problem (upper bound)
        ub_j, p_opt, delta_opt, pbar_opt = solve_adversarial_problem(
            alpha_j, Y, inside, distances, h_func, loss_func,
            loss_lip, h_deriv_sup, omega1, omega2, N,
        )

        lower_bounds.append(lb_j)
        upper_bounds.append(ub_j)

        if ub_j < best_ub:
            best_ub = ub_j
            best_alpha = alpha_j.copy()

        gap = ub_j - lb_j

        if verbose:
            print(
                f"  Iter {it+1:3d}: lb={lb_j:.6f}, ub={ub_j:.6f}, "
                f"gap={gap:.2e}, n_sc={len(scenarios)}"
            )

        if gap <= psi_tol:
            break

        # Add new scenario
        scenarios.append({"pbar": pbar_opt, "delta": delta_opt})

    final_gap = upper_bounds[-1] - lower_bounds[-1] if lower_bounds else float("inf")

    return CuttingPlaneResult(
        alpha=best_alpha,
        obj_value=best_ub,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        n_iterations=len(lower_bounds),
        final_gap=final_gap,
        delta_min=delta_min,
        feasible=True,
        runtime=time.time() - t0,
        n_scenarios=len(scenarios),
    )
