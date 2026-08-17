"""Oracle portfolio optimisation for the UB-CDRO replication.

The oracle solves

    α* = argmin_{α ∈ Δ_6} ρ^h(ell(Y^T α))

where Δ_6 = {α ∈ R_+^6 : Σ α_i = 1} is the unit simplex, ρ^h is the
empirical distortion risk with distortion *h*, and ell is a chosen loss
function applied element-wise to the portfolio returns Y·α.

Because the distortion risk involves sorting (non-smooth in α) SLSQP is used
with multiple random restarts to guard against local optima.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.optimize

from src.risk import empirical_distortion_risk
from src.dgp import generate_samples, generate_conditional_samples

# ---------------------------------------------------------------------------
# Simplex constraint specification (SLSQP format)
# ---------------------------------------------------------------------------

_SIMPLEX_CONSTRAINTS = [
    {"type": "eq",   "fun": lambda a: float(np.sum(a)) - 1.0},
    {"type": "ineq", "fun": lambda a: a},
]
_BOUNDS = [(0.0, 1.0)] * 6


# ---------------------------------------------------------------------------
# Core solver
# ---------------------------------------------------------------------------

def solve_oracle(
    Y_sample: np.ndarray,
    h_func: Callable,
    loss_func: Callable,
    loss_lip: float,
) -> tuple[np.ndarray, float]:
    """Solve the oracle portfolio problem on a fixed sample.

    Minimises the empirical distortion risk

    .. math::
        \\min_{\\alpha \\in \\Delta_6}
        \\hat{\\rho}^h\\!\\left(\\ell(Y \\alpha)\\right)

    using SciPy's SLSQP solver with five random restarts (one uniform start
    plus four Dirichlet draws) to improve robustness against local optima.

    Parameters
    ----------
    Y_sample : np.ndarray
        Shape (N, 6).  Each row is one outcome vector Y_i.
    h_func : callable
        Distortion function, e.g. :func:`~risk.h1` or :func:`~risk.h2`.
    loss_func : callable
        Loss function, e.g. :func:`~risk.loss_linear` or
        :func:`~risk.loss_pwl`.
    loss_lip : float
        Lipschitz constant of *loss_func* (stored for downstream use; not
        consumed by the optimiser itself).

    Returns
    -------
    alpha_star : np.ndarray
        Shape (6,).  Optimal simplex weight vector.
    objective_value : float
        Optimal empirical distortion risk ρ^h(ell(Y·α*)).
    """
    Y_sample = np.asarray(Y_sample, dtype=float)
    n_assets = Y_sample.shape[1]
    bounds = [(0.0, 1.0)] * n_assets
    constraints = [
        {"type": "eq",   "fun": lambda a: float(np.sum(a)) - 1.0},
        {"type": "ineq", "fun": lambda a: a},
    ]

    def objective(alpha: np.ndarray) -> float:
        z = Y_sample @ alpha          # shape (N,): portfolio returns
        losses = loss_func(z)         # shape (N,): realised losses
        return empirical_distortion_risk(losses, h_func)

    # Five starts: uniform portfolio + four random Dirichlet draws
    rng = np.random.default_rng(0)
    starts = [np.ones(n_assets) / n_assets] + [
        rng.dirichlet(np.ones(n_assets)) for _ in range(4)
    ]

    best_val = np.inf
    best_alpha = starts[0].copy()

    for x0 in starts:
        result = scipy.optimize.minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 1000, "disp": False},
        )
        if result.fun < best_val:
            best_val = result.fun
            best_alpha = result.x.copy()

    # Project onto simplex to correct tiny numerical violations
    best_alpha = np.clip(best_alpha, 0.0, 1.0)
    best_alpha /= best_alpha.sum()

    return best_alpha, best_val


# ---------------------------------------------------------------------------
# High-level convenience functions
# ---------------------------------------------------------------------------

def compute_conditional_oracle(
    N_target: int = 200_000,
    seed: int = 42,
    h_func: Callable | None = None,
    loss_func: Callable | None = None,
    loss_lip: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Approximate the conditional oracle E[Y | X ∈ N] via rejection sampling.

    Draws *N_target* samples from the conditional distribution Y | X ∈ N
    using rejection sampling (see :func:`~dgp.generate_conditional_samples`),
    then solves the oracle problem on this large sample.

    Parameters
    ----------
    N_target : int
        Number of accepted (in-set) samples to use.
    seed : int
        RNG seed for reproducibility.
    h_func : callable or None
        Distortion function.  Defaults to :func:`~risk.h1` if *None*.
    loss_func : callable or None
        Loss function.  Defaults to :func:`~risk.loss_linear` if *None*.
    loss_lip : float
        Lipschitz constant of *loss_func*.

    Returns
    -------
    alpha_star : np.ndarray
        Shape (6,).
    objective_value : float
    """
    from src.risk import h1, loss_linear  # local import avoids circularity

    if h_func is None:
        h_func = h1
    if loss_func is None:
        loss_func = loss_linear

    _, Y_cond = generate_conditional_samples(
        N_target=N_target, seed=seed
    )
    return solve_oracle(Y_cond, h_func, loss_func, loss_lip)


def compute_marginal_oracle(
    N_total: int = 200_000,
    seed: int = 42,
    h_func: Callable | None = None,
    loss_func: Callable | None = None,
    loss_lip: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Approximate the marginal oracle using an unconditional sample.

    Draws *N_total* samples from the joint marginal distribution (X, Y)
    and solves the oracle problem on the resulting Y matrix.

    Parameters
    ----------
    N_total : int
        Number of marginal samples to use.
    seed : int
        RNG seed for reproducibility.
    h_func : callable or None
        Distortion function.  Defaults to :func:`~risk.h1` if *None*.
    loss_func : callable or None
        Loss function.  Defaults to :func:`~risk.loss_linear` if *None*.
    loss_lip : float
        Lipschitz constant of *loss_func*.

    Returns
    -------
    alpha_star : np.ndarray
        Shape (6,).
    objective_value : float
    """
    from src.risk import h1, loss_linear  # local import avoids circularity

    if h_func is None:
        h_func = h1
    if loss_func is None:
        loss_func = loss_linear

    _, Y_marg = generate_samples(N=N_total, seed=seed)
    return solve_oracle(Y_marg, h_func, loss_func, loss_lip)
